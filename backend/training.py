"""
In-app voice model training: drives the separate ddsp_training/ tool (its own
venv, own dependency set — deliberately isolated from the real-time
inference backend's venv, mirroring how rvc_training/ was isolated) through
DDSP-SVC's rectified-flow pipeline: split train/val -> preprocess (pitch,
units, volume extraction) -> train -> copy the result into backend/models/
so it shows up in the app's voice list.

New training always goes through DDSP-SVC (not RVC) — RVC training crashes
reliably on this machine's Blackwell GPU during the discriminator's backward
pass (a genuine, unfixed PyTorch/CUDA kernel bug, confirmed across stable and
nightly builds); DDSP-SVC's rectified-flow objective has no discriminator
and doesn't touch that broken kernel. RVC's real-time inference path
(backend/rvc/, backend/ddsp_engine/) is unaffected and stays available for
existing/other RVC models.

Runs in a background thread; reports progress via a callback so the
websocket server can broadcast it live.
"""
import platform
import re
import shutil
import signal
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import os
import scipy.signal
import soundfile as sf
import torch
import yaml

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
DDSP_TOOL_DIR = PROJECT_ROOT / "ddsp_training"
# venv layout differs by platform: Windows uses Scripts\python.exe, POSIX
# uses bin/python3.10 (or bin/python — 3.10 explicitly since that's the
# only version this whole project supports).
if platform.system() == "Windows":
    DDSP_VENV_PYTHON = DDSP_TOOL_DIR / "venv" / "Scripts" / "python.exe"
else:
    DDSP_VENV_PYTHON = DDSP_TOOL_DIR / "venv" / "bin" / "python3.10"
MODELS_DIR = BACKEND_DIR / "models"

DDSP_BASE_CONFIG = DDSP_TOOL_DIR / "configs" / "reflow.yaml"
DDSP_SAMPLE_RATE = 44100  # matches configs/reflow.yaml's data.sampling_rate

VAL_HOLDOUT_FRACTION = 0.10
VAL_HOLDOUT_MAX_SECONDS = 60.0
VAL_HOLDOUT_MIN_SECONDS = 6.0

# Preprocessing: this app's real-time pipeline already gets clean audio fed
# straight to the model, but the SOURCE RECORDINGS used for training were
# going in completely raw -- just resampled, nothing else. Inconsistent
# loudness across a recording (or across multiple recordings, once combined)
# feeds the model a noisy volume-conditioning signal, and long silences waste
# training crops on non-speech and can confuse RMVPE's pitch estimate. Both
# are standard, well-established preprocessing steps for voice cloning.
HIGHPASS_CUTOFF_HZ = 80.0  # strips DC offset/rumble a noise-cancelling mic can still leak
TARGET_RMS_DBFS = -20.0  # common speech-loudness target; matches typical TTS/voice-clone corpora
TRIM_TOP_DB = 35.0  # librosa.effects.trim threshold -- trims leading/trailing silence only
                     # (not internal pauses -- DDSP-SVC's random-crop sampling handles those
                     # fine on its own, and trimming mid-utterance would risk clipping words)


class TrainingError(Exception):
    pass


class TrainingCancelled(Exception):
    pass


def _popen_extra_kwargs() -> dict:
    """start_new_session is POSIX-only (Python's own docs: "the setsid()
    system call will be made ... POSIX only"). taskkill /T (used in
    cancel() on Windows) walks the process tree by PID regardless of how
    it was spawned, so Windows doesn't need an equivalent flag here."""
    if platform.system() == "Windows":
        return {}
    return {"start_new_session": True}


@dataclass
class TrainingProgress:
    stage: str  # "preprocess" | "train" | "done" | "error"
    message: str
    fraction: float  # 0..1, best-effort within the current stage


def _sanitize_name(name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", name).strip("_")
    if not safe:
        raise TrainingError("Voice name must contain at least one letter/number.")
    return safe


def _check_prereqs() -> None:
    if not DDSP_VENV_PYTHON.is_file():
        raise TrainingError(
            f"Training tool venv not found at {DDSP_VENV_PYTHON}. "
            f"Set up ddsp_training/venv first (see README)."
        )
    if not (DDSP_TOOL_DIR / "pretrain" / "contentvec" / "pytorch_model.bin").is_file():
        raise TrainingError("Missing ddsp_training/pretrain/contentvec/pytorch_model.bin")
    if not (DDSP_TOOL_DIR / "pretrain" / "rmvpe" / "model.pt").is_file():
        raise TrainingError("Missing ddsp_training/pretrain/rmvpe/model.pt")
    for fname in ("model", "config.json"):
        if not (DDSP_TOOL_DIR / "pretrain" / "nsf_hifigan" / fname).is_file():
            raise TrainingError(f"Missing ddsp_training/pretrain/nsf_hifigan/{fname}")


def _preprocess_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """High-pass filter (strip DC offset/rumble) -> trim leading/trailing
    silence -> RMS-normalize to a consistent target loudness. Order matters:
    trimming before normalizing means near-silent lead-in/lead-out doesn't
    skew the RMS measurement, and filtering before trimming means the
    trim's energy threshold isn't thrown off by low-frequency rumble."""
    sos = scipy.signal.butter(2, HIGHPASS_CUTOFF_HZ, btype="highpass", fs=sample_rate, output="sos")
    audio = scipy.signal.sosfiltfilt(sos, audio).astype(np.float32)

    trimmed, _ = librosa.effects.trim(audio, top_db=TRIM_TOP_DB)
    if len(trimmed) > 0:
        audio = trimmed

    rms = np.sqrt(np.mean(audio**2))
    if rms > 1e-6:  # avoid dividing by ~0 on a silent/empty clip
        target_rms = 10 ** (TARGET_RMS_DBFS / 20)
        audio = audio * (target_rms / rms)
        peak = np.abs(audio).max()
        if peak > 0.99:  # normalizing a spiky recording can push transient peaks into clipping
            audio = audio * (0.99 / peak)

    return audio.astype(np.float32)


def _prepare_training_data(source_paths: list[Path], work_dir: Path, sample_rate: int) -> None:
    """Preprocesses and splits EACH source recording independently, writing
    all of them into the same shared work_dir/train/audio/ and
    work_dir/val/audio/ directories. DDSP-SVC's AudioDataset scans those
    directories for every .wav file it finds — training on multiple
    recordings needs no changes on the training-tool side, just multiple
    files landing in the same place with unique names.

    Each file gets its own held-out validation tail (rather than one holdout
    from a concatenation) so validation always covers speech actually seen
    in every recording, not just whichever file happens to be last.

    DDSP-SVC (unlike RVC) accepts whole long .wav files directly — no
    pre-slicing into short segments needed, its own AudioDataset samples
    random duration-second crops per training step."""
    train_dir = work_dir / "train" / "audio"
    val_dir = work_dir / "val" / "audio"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    seen_stems: set[str] = set()
    for source_path in source_paths:
        audio, _ = librosa.load(str(source_path), sr=sample_rate, mono=True)
        audio = _preprocess_audio(audio, sample_rate)
        total_seconds = len(audio) / sample_rate

        val_seconds = min(total_seconds * VAL_HOLDOUT_FRACTION, VAL_HOLDOUT_MAX_SECONDS)
        if val_seconds < VAL_HOLDOUT_MIN_SECONDS:
            val_seconds = min(VAL_HOLDOUT_MIN_SECONDS, total_seconds * 0.5)
        val_samples = max(1, int(val_seconds * sample_rate))

        train_audio = audio[:-val_samples] if val_samples < len(audio) else audio[:1]
        val_audio = audio[-val_samples:]

        # Disambiguate same-named files from different folders (e.g. two
        # phones both producing "recording.m4a") so neither silently
        # overwrites the other.
        stem = source_path.stem
        unique_stem = stem
        suffix = 2
        while unique_stem in seen_stems:
            unique_stem = f"{stem}_{suffix}"
            suffix += 1
        seen_stems.add(unique_stem)

        sf.write(train_dir / f"{unique_stem}.wav", train_audio, sample_rate)
        sf.write(val_dir / f"{unique_stem}.wav", val_audio, sample_rate)


class TrainingManager:
    def __init__(self):
        self._thread: threading.Thread | None = None
        self.is_training = False
        self._current_proc: subprocess.Popen | None = None
        self._cancelled = False

    def start(
        self,
        source_file_paths: list[str],
        voice_name: str,
        epochs: int = 20,
        on_progress=None,
    ) -> None:
        if self.is_training:
            raise TrainingError("A training run is already in progress.")
        if not source_file_paths:
            raise TrainingError("Select at least one recording to train on.")
        self.is_training = True
        self._cancelled = False
        self._thread = threading.Thread(
            target=self._run, args=(source_file_paths, voice_name, epochs, on_progress), daemon=True
        )
        self._thread.start()

    def cancel(self) -> None:
        """Kills the currently-running step's whole process tree (train_reflow.py
        spawns its own dataloader worker processes — killing just the top
        process would orphan those). os.killpg/getpgid are POSIX-only (don't
        exist on Windows at all — calling them there raises AttributeError),
        so this branches per platform."""
        self._cancelled = True
        if self._current_proc is None or self._current_proc.poll() is not None:
            return
        pid = self._current_proc.pid
        if platform.system() == "Windows":
            # taskkill /T walks and kills the whole descendant process tree
            # by PID, independent of how the process was spawned.
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
            )
        else:
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            except ProcessLookupError:
                pass

    def _emit(self, on_progress, stage: str, message: str, fraction: float) -> None:
        if on_progress is not None:
            on_progress(TrainingProgress(stage=stage, message=message, fraction=fraction))

    def _check_cancelled(self) -> None:
        if self._cancelled:
            raise TrainingCancelled()

    def _run_step(self, cmd: list[str], cwd: Path) -> None:
        self._check_cancelled()
        proc = subprocess.Popen(
            cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, **_popen_extra_kwargs(),
        )
        self._current_proc = proc
        output_lines: list[str] = []
        for line in proc.stdout:
            output_lines.append(line)
            if len(output_lines) > 60:
                output_lines.pop(0)
        proc.wait()
        self._current_proc = None
        if self._cancelled:
            raise TrainingCancelled()
        if proc.returncode != 0:
            tail = "".join(output_lines[-40:])
            raise TrainingError(f"Command failed: {' '.join(cmd)}\n{tail}")

    def _write_generated_config(self, exp_name: str, epochs: int) -> Path:
        """Clones configs/reflow.yaml with data.train_path/valid_path/env.expdir
        rewritten to a fresh per-run location, and train.epochs/interval_val/
        interval_force_save rewritten for this run's target length — same
        role as RVC's old _build_filelist_and_config(), just YAML-key
        rewriting instead of filelist/index math. A per-run copy avoids
        racing/polluting the vendored default config across runs."""
        with open(DDSP_BASE_CONFIG, "r") as f:
            config = yaml.safe_load(f)

        data_dir = DDSP_TOOL_DIR / "data" / "_generated" / exp_name
        exp_dir = DDSP_TOOL_DIR / "exp" / exp_name

        config["data"]["train_path"] = str(data_dir / "train")
        config["data"]["valid_path"] = str(data_dir / "val")
        config["env"]["expdir"] = str(exp_dir)
        # configs/reflow.yaml hardcodes device: cuda (the tool assumes GPU
        # training). Unlike preprocess.py (which takes its own -d/--device
        # CLI flag and ignores this key), train_reflow.py reads args.device
        # straight from this config with no override anywhere -- so on a
        # CPU-only machine it was calling torch.cuda.set_device() and
        # crashing with "module 'torch._C' has no attribute
        # '_cuda_setDevice'" (confirmed empirically), never even reaching
        # the actual training loop. Match whatever device this backend
        # itself is running inference on.
        config["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        if not torch.cuda.is_available():
            # configs/reflow.yaml also hardcodes train.amp_dtype: fp16 (a
            # GPU-only mixed-precision choice). On CPU that made
            # solver.py's autocast(device_type='cpu', dtype=torch.float16)
            # path run real ops in float16, and PyTorch's CPU backend
            # doesn't implement several of them at all for half precision --
            # confirmed empirically with "NotImplementedError: exp_vml_cpu
            # not implemented for 'ComplexHalf'" the moment the harmonic
            # synthesis step ran. fp32 skips autocast entirely (see the
            # `if dtype == torch.float32` branch in solver.py's train loop),
            # which is the only value guaranteed not to hit a CPU kernel gap
            # like this one -- slower than fp16 would be on a GPU, but nothing
            # on this machine benefits from fp16 anyway (no Tensor Cores).
            config["train"]["amp_dtype"] = "fp32"
        # Matches RVC's prior behavior (save_every_epoch == total_epoch: a
        # single checkpoint at the very end), kept simple and predictable.
        target = max(1, epochs)
        config["train"]["epochs"] = target
        config["train"]["interval_val"] = target
        config["train"]["interval_force_save"] = target

        generated_dir = DDSP_TOOL_DIR / "configs" / "_generated"
        generated_dir.mkdir(parents=True, exist_ok=True)
        config_path = generated_dir / f"{exp_name}.yaml"
        with open(config_path, "w") as f:
            yaml.safe_dump(config, f)
        return config_path

    def _run(self, source_file_paths: list[str], voice_name: str, epochs: int, on_progress) -> None:
        try:
            _check_prereqs()
            exp_name = _sanitize_name(voice_name)
            source_paths = [Path(p) for p in source_file_paths]
            for p in source_paths:
                if not p.is_file():
                    raise TrainingError(f"Source file not found: {p}")

            py = str(DDSP_VENV_PYTHON)

            n = len(source_paths)
            self._emit(
                on_progress, "preprocess",
                f"Preprocessing and splitting {n} recording{'s' if n != 1 else ''} into train/validation clips...",
                0.0,
            )
            data_dir = DDSP_TOOL_DIR / "data" / "_generated" / exp_name
            if data_dir.exists():
                shutil.rmtree(data_dir)
            _prepare_training_data(source_paths, data_dir, DDSP_SAMPLE_RATE)

            exp_dir = DDSP_TOOL_DIR / "exp" / exp_name
            if exp_dir.exists():
                shutil.rmtree(exp_dir)
            config_path = self._write_generated_config(exp_name, epochs)

            self._emit(on_progress, "preprocess", "Extracting pitch/units/volume features...", 0.05)
            # -j 1: ddsp_training's preprocess.py defaults to a
            # ProcessPoolExecutor with 2 worker processes. On Windows that
            # pool uses the 'spawn' start method, which pickles this whole
            # process's config/device args to hand to each worker — and that
            # pickling step reliably crashes here with a cryptic
            # "TypeError: 'NoneType' object is not callable" inside
            # multiprocessing's reduction.dump, confirmed empirically on this
            # machine. Forcing single-process preprocessing sidesteps
            # spawn/pickling entirely; slower for a large dataset, but for
            # the short recordings this app trains from the difference is
            # seconds, not worth the reliability cost of debugging Windows
            # ProcessPoolExecutor internals.
            self._run_step(
                [py, "preprocess.py", "-c", str(config_path), "-j", "1"],
                cwd=DDSP_TOOL_DIR,
            )

            self._emit(on_progress, "train", f"Training (0/{epochs})...", 0.1)
            training_output = self._run_training(config_path, epochs, on_progress)

            # DDSP-SVC's train_reflow.py, same as RVC's train.py before it,
            # never checks its own exit code against what actually happened
            # inside — treat "no checkpoint produced" as the real failure
            # signal, and surface whatever the process printed (e.g. a
            # native crash traceback) instead of a bare file-missing message.
            checkpoints = sorted(
                exp_dir.glob("model_*.pt"),
                key=lambda p: int(p.stem.split("_")[1]) if p.stem.split("_")[1].isdigit() else -1,
            )
            if not checkpoints:
                raise TrainingError(
                    "Training did not produce a checkpoint — it crashed or was "
                    f"killed before finishing (no model_*.pt in {exp_dir}). "
                    f"Last training output:\n{training_output}"
                )
            latest = checkpoints[-1]

            self._emit(on_progress, "train", "Copying trained model...", 0.95)
            dest_dir = MODELS_DIR / exp_name
            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            dest_dir.mkdir(parents=True)
            shutil.copy(latest, dest_dir / "model.pt")
            shutil.copy(exp_dir / "config.yaml", dest_dir / "config.yaml")

            self._emit(on_progress, "done", f"Done — {exp_name} is ready to load.", 1.0)
        except TrainingCancelled:
            self._emit(on_progress, "error", "Training cancelled.", 0.0)
        except TrainingError as e:
            self._emit(on_progress, "error", str(e), 0.0)
        except Exception as e:
            self._emit(on_progress, "error", f"Unexpected error: {e}", 0.0)
        finally:
            self.is_training = False
            self._current_proc = None

    # Substrings that show up when the training subprocess dies from a native
    # crash (e.g. a CUDA kernel access violation) rather than a clean Python
    # exception. The vendored training tool's own exit code is useless for
    # detecting this (see the comment in _run), so output content is the only
    # signal available. Engine-agnostic — this exact mechanism was already
    # validated against the RVC crash this machine is prone to.
    _CRASH_SIGNATURES = (
        "Windows fatal exception",
        "Fatal Python error",
        "Segmentation fault",
    )

    def _run_training(self, config_path: Path, epochs: int, on_progress) -> str:
        self._check_cancelled()
        py = str(DDSP_VENV_PYTHON)
        cmd = [py, "train_reflow.py", "-c", str(config_path)]
        # PYTHONFAULTHANDLER makes a native crash print a low-level thread/stack
        # dump before the process dies, instead of vanishing with no diagnostic
        # output at all — that dump is what _CRASH_SIGNATURES looks for below.
        env = {**os.environ, "PYTHONFAULTHANDLER": "1"}
        proc = subprocess.Popen(
            cmd, cwd=str(DDSP_TOOL_DIR), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            **_popen_extra_kwargs(),
        )
        self._current_proc = proc
        # Anchored to also require "epoch:" on the same line -- a bare
        # "step:\s*(\d+)" also matches the rectified-flow sampler's own
        # internal step counter during the post-epoch validation audio
        # generation (e.g. "step: 100" out of a 100-step sampling loop),
        # which isn't training progress at all. Confirmed empirically: without
        # this, max_step_seen latched onto that unrelated 100 and every
        # subsequent progress update falsely reported "Training (100/N)".
        step_re = re.compile(r"epoch:\s*\d+.*step:\s*(\d+)")
        last_lines: list[str] = []
        # DDSP-SVC's dataset can yield more than one batch per "epoch" for a
        # real (non-trivial-length) training clip, so the step counter isn't
        # always a clean 1:1 match with the "epoch" count reflected in
        # train.epochs (confirmed empirically: step observed dropping back
        # down mid-run before climbing past the target again). Track the
        # running max so the reported fraction never visibly regresses, even
        # though the underlying training is progressing correctly either way.
        max_step_seen = 0
        for line in proc.stdout:
            last_lines.append(line)
            if len(last_lines) > 300:
                last_lines.pop(0)
            m = step_re.search(line)
            if m:
                max_step_seen = max(max_step_seen, int(m.group(1)))
                self._emit(
                    on_progress, "train", f"Training ({max_step_seen}/{epochs})...",
                    min(0.1 + 0.85 * max_step_seen / max(1, epochs), 0.99),
                )
        proc.wait()
        self._current_proc = None
        if self._cancelled:
            raise TrainingCancelled()
        tail = "".join(last_lines[-60:])
        if proc.returncode != 0:
            raise TrainingError(f"Training process failed:\n{tail}")
        if any(sig in "".join(last_lines) for sig in self._CRASH_SIGNATURES):
            raise TrainingError(
                "Training crashed (native error, likely a GPU/CUDA kernel "
                f"failure) even though the process reported success:\n{tail}"
            )
        return tail
