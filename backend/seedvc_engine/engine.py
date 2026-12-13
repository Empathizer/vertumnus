"""Wraps the seed-vc-realtime subprocess (vertumnus_ipc_server.py) behind the
same interface rvc/streaming.py's RealtimeConverter already exposes, so
AudioPipeline can use it as a drop-in converter without any changes to its
worker loop, dual-output (virtual mic + monitor) routing, noise gate, or
effect chain.

seed-vc-realtime lives in its own venv (own pinned torch/transformers/funasr/
modelscope versions that would conflict with backend/venv's RVC dependencies
-- same isolation reasoning as rvc_training/), so this talks to it as a
subprocess over stdin/stdout rather than importing it directly. Unlike RVC,
this process doesn't touch any audio device itself -- AudioPipeline owns the
microphone and all outputs, and just pipes blocks of audio through this one
for the model math. That split (rather than driving seed-vc-realtime's own
start_stream()/stop_stream(), which owns exactly one input+output device
pair) is what lets Vertumnus keep its existing virtual-mic + separate
self-monitor dual output working for this engine too.
"""
import json
import os
import platform
import re
import subprocess
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SEEDVC_DIR = PROJECT_ROOT / "seed-vc-realtime"
if platform.system() == "Windows":
    SEEDVC_VENV_PYTHON = SEEDVC_DIR / "venv" / "Scripts" / "python.exe"
else:
    SEEDVC_VENV_PYTHON = SEEDVC_DIR / "venv" / "bin" / "python3.10"

HANDSHAKE_RE = re.compile(r"HANDSHAKE (\{.*\})")
STARTUP_TIMEOUT_S = 120.0  # model loading + first-run HF download can be slow


class SeedVCNotFoundError(Exception):
    pass


class SeedVCEngineError(Exception):
    pass


def check_seedvc_available() -> None:
    if not SEEDVC_VENV_PYTHON.is_file():
        raise SeedVCNotFoundError(
            f"seed-vc-realtime venv not found at {SEEDVC_VENV_PYTHON}. "
            f"Set up seed-vc-realtime/venv first (see README)."
        )


_seedvc_gpu_kind_cache: str | None = None


def seedvc_gpu_kind() -> str:
    """Which GPU seed-vc-realtime's OWN venv can use: "cuda", "rocm" or "cpu".

    Asked of that venv directly rather than inferred from this process's
    torch, because the two can differ: on an AMD Radeon machine the backend
    venv is a CPU-only torch (Python 3.10 for fairseq, which AMD's ROCm
    wheels don't support) while seed-vc-realtime's venv has a ROCm torch on
    Python 3.12 -- and ROCm torch reports through torch.cuda just like an
    NVIDIA build (torch.version.hip tells them apart). Cached for the process
    lifetime: the venv's torch build doesn't change while the backend runs.
    """
    global _seedvc_gpu_kind_cache
    if _seedvc_gpu_kind_cache is not None:
        return _seedvc_gpu_kind_cache
    kind = "cpu"
    if SEEDVC_VENV_PYTHON.is_file():
        try:
            out = subprocess.run(
                [str(SEEDVC_VENV_PYTHON), "-c",
                 "import torch; print('GPUKIND=' + ('cpu' if not torch.cuda.is_available() "
                 "else 'rocm' if getattr(torch.version, 'hip', None) else 'cuda'))"],
                # ROCm torch's first import on Windows can be slow.
                capture_output=True, text=True, timeout=180,
            )
            for line in out.stdout.splitlines():
                if line.startswith("GPUKIND="):
                    kind = line.split("=", 1)[1].strip()
        except (OSError, subprocess.SubprocessError):
            kind = "cpu"
    _seedvc_gpu_kind_cache = kind
    return kind


def seedvc_default_block_time() -> float:
    """Default seed-vc-realtime block size for this machine, in seconds.

    cuda 0.3s: upstream's own default, confirmed fine on an RTX 5060 Ti.
    rocm 0.5s: on an RX 7600 XT inference averaged ~180ms per 0.3s block but
      with spikes past 0.3s, which -- with the pipeline's backlog cap -- were
      heard as the voice cutting out mid-word. A bigger block gives headroom
      at ~0.2s more delay.
    cpu/mps 1.5s: see pipeline.py's comment on slow hardware.
    VERTUMNUS_SEEDVC_BLOCK_TIME overrides all of these, for tuning.
    """
    override = os.environ.get("VERTUMNUS_SEEDVC_BLOCK_TIME")
    if override:
        try:
            return float(override)
        except ValueError:
            pass
    return {"cuda": 0.3, "rocm": 0.5}.get(seedvc_gpu_kind(), 1.5)


# realtime_vc_engine.py only ever reads ONE reference file and only uses the
# first `max_prompt_length` seconds of it (see its reference_wav loading) --
# giving it several short files back-to-back as one clip lets that window
# span more phonetic variety than a single short/quiet take would, which is
# a genuine quality lever the underlying engine has no native support for
# (there's no multi-clip embedding averaging in it at all).
_COMBINED_REFERENCE_SR = 24000
_GAP_SECONDS = 0.3


def build_combined_reference(paths: list[str]) -> str:
    """Concatenates multiple reference clips (with a short silence gap
    between each) into one temp WAV file and returns its path, for use as
    the single `reference_audio_path` seed-vc-realtime accepts. Raises
    SeedVCEngineError if a file can't be read at all -- letting the whole
    load fail loudly beats silently cloning a partial/wrong voice."""
    import tempfile

    import librosa
    import numpy as np
    import soundfile as sf

    if len(paths) == 1:
        return paths[0]

    gap = np.zeros(int(_COMBINED_REFERENCE_SR * _GAP_SECONDS), dtype=np.float32)
    pieces = []
    for i, p in enumerate(paths):
        try:
            audio, _ = librosa.load(p, sr=_COMBINED_REFERENCE_SR, mono=True)
        except Exception as e:
            raise SeedVCEngineError(f"Failed to read reference audio '{p}': {e}") from e
        if i > 0:
            pieces.append(gap)
        pieces.append(audio.astype(np.float32))

    combined = np.concatenate(pieces)
    fd, out_path = tempfile.mkstemp(prefix="vertumnus_seedvc_ref_", suffix=".wav")
    os.close(fd)
    sf.write(out_path, combined, _COMBINED_REFERENCE_SR)
    return out_path


class SeedVCRealtimeConverter:
    """Same duck-typed interface as RealtimeConverter:
    .target_sample_rate, .block_frame, .last_infer_ms, .f0_up_key (unused here
    -- Seed-VC's zero-shot cloning has no pitch-shift knob, but pipeline.py's
    set_voice_pitch() sets this attribute unconditionally, so it must exist),
    latency_seconds(), and process_block(indata) -> np.ndarray.
    """

    def __init__(
        self,
        reference_audio_path: str,
        diffusion_steps: int = 10,
        block_time: float = 0.3,
        crossfade_time: float = 0.05,
        extra_time_ce: float = 2.5,
        extra_time: float = 0.5,
        extra_time_right: float = 0.02,
        inference_cfg_rate: float = 0.7,
        max_prompt_length: float = 3.0,
    ):
        check_seedvc_available()
        self.f0_up_key = 0  # unused -- see class docstring
        self.last_infer_ms = 0.0
        self._block_time = block_time
        self._extra_time = extra_time

        self._cmd = [
            str(SEEDVC_VENV_PYTHON), "vertumnus_ipc_server.py",
            "--reference-audio", reference_audio_path,
            "--diffusion-steps", str(diffusion_steps),
            "--block-time", str(block_time),
            "--crossfade-time", str(crossfade_time),
            "--extra-time-ce", str(extra_time_ce),
            "--extra-time", str(extra_time),
            "--extra-time-right", str(extra_time_right),
            "--inference-cfg-rate", str(inference_cfg_rate),
            "--max-prompt-length", str(max_prompt_length),
        ]
        self._env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
        self._session_started = False
        self._spawn()

    def _spawn(self) -> None:
        """(Re-)launches the subprocess from scratch. Split out of __init__ so
        restart() can call it again later -- see restart()'s docstring for why
        a fresh process (not just a fresh audio session) is needed on every
        Start, not only on the very first one."""
        try:
            self._proc = subprocess.Popen(
                self._cmd, cwd=str(SEEDVC_DIR), env=self._env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
        except OSError as e:
            raise SeedVCEngineError(f"Failed to start seed-vc-realtime process: {e}") from e

        self._stderr_lines: list[str] = []
        self._stderr_lock = threading.Lock()

        samplerate = None
        block_frame = None
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                tail = "".join(self._stderr_lines[-40:])
                raise SeedVCEngineError(f"seed-vc-realtime process exited during startup:\n{tail}")
            line = self._proc.stderr.readline()
            if not line:
                continue
            decoded = line.decode(errors="replace").rstrip()
            self._remember_stderr(decoded)
            m = HANDSHAKE_RE.search(decoded)
            if m:
                handshake = json.loads(m.group(1))
                samplerate = handshake["samplerate"]
                block_frame = handshake["block_frame"]
                break
        if samplerate is None:
            self._proc.kill()
            tail = "".join(self._stderr_lines[-40:])
            raise SeedVCEngineError(f"seed-vc-realtime did not start within {STARTUP_TIMEOUT_S}s:\n{tail}")

        self.target_sample_rate = samplerate
        self.block_frame = block_frame
        self._block_bytes = block_frame * 4  # float32

        # Keep draining stderr after the handshake -- an unread pipe fills its
        # OS buffer and blocks the child's next print(), which would silently
        # stall conversion.
        self._drain_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._drain_thread.start()

    def restart(self) -> None:
        """Kills and relaunches the subprocess with the same reference
        clip/settings, discarding all of the underlying engine's internal
        streaming state (VAD speech-detected flag, its pending/cache buffers,
        the rolling input_wav/input_wav_res audio history, SOLA crossfade
        buffer). AudioPipeline calls this on every explicit Start, not just
        the first one after Load.

        Why this is needed: the engine instance inside the subprocess lives
        for as long as the subprocess does, and _process_block() (see
        vertumnus_ipc_server.py) is called on it continuously across
        however many Start/Stop cycles happen without a fresh Load --
        Stop only closes this app's own audio streams, it was never wired to
        reset anything inside the long-lived engine. Its voice-activity gate
        is a stateful streaming detector (self.vad_speech_detected /
        vad_pos_start in realtime_vc_engine.py's _process_block) that mutes
        all output entirely until it positively detects a speech segment
        start -- confirmed in practice to be sensitive to exactly this kind
        of gap-then-resume pattern (a Stop leaves it fed zero audio for an
        arbitrary length of time, then Start resumes with the VAD's
        wall-clock-timed internal reset/degradation logic in a state a truly
        fresh session would never be in), which reproduced as "audio device
        setup is identical, Start looks running, but the converted voice
        never reaches the other person" after a Stop -> Start -> talk cycle.
        A full process restart is the only reset surface available without
        modifying the vendored wire protocol -- there's no partial-reset
        command in it -- so this accepts a few seconds of reload latency on
        every Start in exchange for guaranteed-correct state.
        """
        self.close()
        self._spawn()

    def begin_session(self) -> None:
        """Call this at the start of every audio session (every Start, not
        just the first one after Load) instead of calling restart() directly
        -- restarts the subprocess only if it has already handled a prior
        session, since a freshly spawned subprocess (right after Load, before
        any Start yet) is already in a clean state and doesn't need the
        several-second reload cost restart() pays. See restart()'s docstring
        for why a restart is needed at all on later sessions."""
        if self._session_started:
            self.restart()
        self._session_started = True

    def _remember_stderr(self, line: str) -> None:
        with self._stderr_lock:
            self._stderr_lines.append(line)
            if len(self._stderr_lines) > 200:
                self._stderr_lines.pop(0)

    def _drain_stderr(self) -> None:
        for line in self._proc.stderr:
            self._remember_stderr(line.decode(errors="replace").rstrip())

    def latency_seconds(self) -> float:
        """Rough algorithmic look-ahead estimate (2 x block_time + extra_time
        right-context), mirroring seed-vc-realtime's own reported breakdown --
        informational only, not used for any audio-correctness math here."""
        return 2 * self._block_time + self._extra_time

    def process_block(self, indata) -> "object":
        import numpy as np

        t0 = time.perf_counter()
        if self._proc.poll() is not None:
            tail = "".join(self._stderr_lines[-20:])
            raise SeedVCEngineError(f"seed-vc-realtime process has exited:\n{tail}")
        try:
            self._proc.stdin.write(indata.astype("<f4").tobytes())
            self._proc.stdin.flush()
            raw = self._proc.stdout.read(self._block_bytes)
        except (BrokenPipeError, OSError) as e:
            tail = "".join(self._stderr_lines[-20:])
            raise SeedVCEngineError(f"seed-vc-realtime pipe broke: {e}\n{tail}") from e
        if len(raw) < self._block_bytes:
            tail = "".join(self._stderr_lines[-20:])
            raise SeedVCEngineError(f"seed-vc-realtime short read ({len(raw)}/{self._block_bytes} bytes):\n{tail}")
        out = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        # Confirmed in live-mic testing: a NaN/Inf block (likely a division-by-
        # near-zero edge case in the underlying engine's SOLA cross-correlation
        # on a near-silent block -- never hit in file-based testing, which
        # never had true silence) crashes downstream librosa.resample with
        # "Audio buffer is not finite everywhere", which is uncaught where
        # AudioPipeline calls it and kills the whole worker thread silently.
        # One bad block becoming a dropped/silent block is a far better
        # failure mode than that.
        if not np.isfinite(out).all():
            out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        self.last_infer_ms = (time.perf_counter() - t0) * 1000
        return out

    def close(self) -> None:
        if self._proc.poll() is not None:
            return
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
