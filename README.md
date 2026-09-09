# Vertumnus

Real-time desktop voice changer: mic in, converted voice out, to a virtual
microphone any app (Discord, Zoom, WhatsApp Desktop, OBS, games) can pick up.

Backend: Python (PyTorch + RVC voice conversion + pedalboard DSP). Frontend:
Tauri (Rust) + React + TypeScript, talking to the backend over a local
websocket (`ws://127.0.0.1:8765`).

## 0. Windows quickstart (one command)

From the project root, in an ordinary (non-admin) terminal:

```
setup.bat
```

This installs everything it can via `winget` (Python 3.10, Rust, Node.js,
ffmpeg — only whatever's actually missing), then runs the backend Python
setup (venv, cu128 torch, dependencies, `check_gpu.py`) and `npm install`
for the frontend. It's safe to re-run — every step checks before acting.
It may ask you to reopen the terminal once (so a freshly-installed tool's
PATH takes effect) and re-run itself; just follow what it prints.

**Not automated on purpose** (both need your explicit consent/interaction):
- **VB-Cable** (virtual microphone) — download and install from
  vb-audio.com/Cable, then reboot. Silently installing a system audio
  driver isn't something a setup script should do without you seeing it.
- **NVIDIA driver** — update via GeForce Experience or nvidia.com if
  `check_gpu.py` reports it's too old.

This was built and validated on macOS (no Windows machine was available
during development) — each step either mirrors a fix validated the hard
way on Mac, or is a best-effort `winget` install with a printed fallback if
that package ID doesn't resolve. If a step fails, read what it printed
rather than assuming the whole script is broken.

Once `setup.bat` finishes and both manual items above are done, skip to
[Running](#4-running).

## 1. Install prerequisites (manual path / macOS)

### Windows 11 (primary target — NVIDIA GPU accelerated)

Prefer `setup.bat` above. Manually, you need:

1. **NVIDIA driver 580.82+** — required for CUDA 12.8. Update via GeForce
   Experience or nvidia.com if needed.
2. **VB-Cable** (virtual microphone) — download and install from
   vb-audio.com/Cable, then reboot. This creates a "CABLE Input" playback
   device (what this app outputs to) and a "CABLE Output" recording device
   (what Discord/Zoom/etc. should select as their microphone).
3. **Python 3.10.11** — install from python.org, and make sure the `py`
   launcher is on PATH (the installer does this by default). Do not use
   3.11/3.12 — RVC's dependencies (fairseq) need 3.10.
4. **Node.js** (LTS) and **Rust** (via rustup.rs) — needed to build the
   Tauri frontend shell.
5. **ffmpeg** — on PATH, needed to decode mp3/m4a/ogg files (test-audio
   playback and voice-model training source files). `winget install
   Gyan.FFmpeg` or download from ffmpeg.org.

### macOS (dev/testing machine — CPU/MPS only, no NVIDIA GPU)

1. **BlackHole** (virtual microphone): `brew install blackhole-2ch`, then
   reboot. If audio through it plays at the wrong speed/pitch, check
   BlackHole's nominal sample rate in Audio MIDI Setup — the app resamples
   to whatever rate it reports, but a stale/unexpected rate there is worth
   ruling out first.
2. **Python 3.10**: `brew install python@3.10`
3. **ffmpeg**: `brew install ffmpeg` — needed to decode mp3/m4a/ogg files.
4. Node.js and Rust as above, if building the frontend here too.

Voice conversion is much slower on macOS since there's no CUDA — expect
higher latency there. Treat Mac as a dev/UI-testing target, not the
performance target.

## 2. Backend setup

```
cd backend
./setup.sh        # macOS
setup.bat         # Windows
```

This creates a `venv` with Python 3.10, installs PyTorch **separately** from
`requirements.txt` (never put torch in requirements.txt — it needs a specific
index URL per platform), installs the rest of the dependencies, and runs
`check_gpu.py`.

**Windows** installs the CUDA 12.8 (cu128) build, required for the RTX 5060
Ti's Blackwell (sm_120) architecture — standard pip wheels (cu118/cu121) do
NOT include sm_120 kernels and will crash with "no kernel image is available
for execution on the device":

```
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

If `check_gpu.py`'s CUDA matmul crashes with that error, switch to the
nightly cu128 line (commented in `setup.bat`):

```
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
```

The CUDA runtime + cuDNN ship bundled inside the torch wheel — do not install
a separate CUDA toolkit.

**Confirm before continuing to voice conversion:** `check_gpu.py` should
print `torch.cuda.is_available(): True`, a device name containing
`NVIDIA GeForce RTX 5060 Ti`, and "Matmul succeeded."

## 3. Voice models

This app does not bundle any pretrained voices. You need:

1. **HuBERT content encoder** (required for all RVC models — a generic
   speech feature extractor, not a voice): download `hubert_base.pt` from
   https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt
   and place it at `backend/models/hubert_base.pt`.
2. **Your voice model**: an RVC `.pth` file you trained yourself or that is
   licensed for your use, optionally with a matching `.index` file (same
   filename stem, e.g. `myvoice.pth` + `myvoice.index`). Drop both into
   `backend/models/`, then pick it from the app's Voice model dropdown.

   **There is no in-app training UI anymore** (it was removed — Seed-VC,
   below, replaced the need for it for most day-to-day use). To train a new
   RVC `.pth` from scratch, run the standalone `rvc_training/` tool directly
   (see its own setup just below) or the standalone `ddsp_training/` tool
   (see "DDSP-SVC training tool setup" further down) and copy the result
   into `backend/models/` by hand — both are ordinary command-line tools,
   just no longer wired into the app's UI. **Prefer RVC for training, not
   DDSP-SVC** — DDSP-SVC's output quality had a real, confirmed ceiling in
   testing (robotic/noisy at every tested `t_start`) and was only used
   in-app while RVC training was broken on this machine's GPU; RVC real-time
   *inference* (loading an existing `.pth` model, below) was never affected
   by that and still works fine. RVC training on a Blackwell GPU (RTX 5060
   Ti, sm_120) crashes during the discriminator's backward pass — a genuine
   unfixed PyTorch/CUDA kernel bug, see `rvc_training_gpu_issue_summary.md`
   and `rvc_gpu_fix_resume.md` — so train on CPU or a non-Blackwell GPU until
   that's resolved, or use Seed-VC instead (no training needed at all).

   The `rvc_training/` tool below is needed if you want to train your own
   RVC `.pth`, or already have (or are given) a pre-trained one. First time
   only, it needs its own one-time setup:
   ```
   git clone --branch 2.2.231006 --depth 1 https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git rvc_training
   cd rvc_training
   py -3.10 -m venv venv
   venv\Scripts\activate.bat
   python -m pip install "pip<24.1"
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```
   Then download the pretrained base checkpoints and HuBERT into
   `rvc_training/assets/pretrained_v2/` (`f0G40k.pth`, `f0D40k.pth`) and
   `rvc_training/assets/hubert/hubert_base.pt` — same URLs as above, plus
   `https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/pretrained_v2/f0G40k.pth`
   and `.../f0D40k.pth`.

   One known snag from developing this on Mac that may resurface on a fresh
   Windows clone: this training tool's `infer/lib/audio.py` uses an older
   PyAV API (`av.open(path, "rb")` and `add_stream(fmt, channels=1)`) that
   newer `av` wheels reject. If preprocessing fails with an `av`-related
   error, open that file and change `"rb"`/`"wb"` to `"r"`/`"w"`, and
   replace the `channels=1` argument to `add_stream` with a separate
   `ostream.layout = "mono"` line after it — same fix either platform.

### DDSP-SVC training tool setup

This is what actually trains new voices in this app (see above). Separate
venv, own dependency set, deliberately isolated from the real-time inference
backend's venv — same pattern as `rvc_training/`.

```
git clone --branch 6.3 --depth 1 https://github.com/yxlllc/DDSP-SVC.git ddsp_training
cd ddsp_training
py -3.10 -m venv venv
venv\Scripts\activate.bat
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

The clone on this machine is pinned to commit `3635301` ("optimize") on
branch `6.3` — `--depth 1` above gets you the tip of that branch, which may
have moved on since; pin to that exact commit if you need a byte-identical
checkout. torch was installed separately (not via `requirements.txt`, which
doesn't pin it) from the `cu130` wheel index — confirmed working on this
machine's Blackwell (RTX 5060 Ti, sm_120) GPU at `torch==2.11.0+cu130` /
`torchaudio==2.11.0+cu130`. Unlike the main backend, this did **not** need
the nightly-cu128 workaround — by the time of this setup, stable cu130
wheels already supported sm_120. The exact `pip install` command run to get
there isn't recoverable from shell history; the versions above are what's
actually installed and known to work, so installing those pinned versions
directly is the safer bet if the latest cu130 wheel behaves differently by
the time you read this.

Full dependency set actually installed in this venv (`pip freeze`), in case
`requirements.txt` drifts from what was validated here:

```
absl-py==2.5.0
annotated-doc==0.0.5
anyio==4.14.2
audioread==3.1.0
certifi==2026.7.22
cffi==2.1.1
charset-normalizer==3.5.1
click==8.4.2
colorama==0.4.6
contourpy==1.3.2
cycler==0.12.1
decorator==5.3.1
einops==0.8.2
exceptiongroup==1.3.1
filelock==3.32.3
fonttools==4.63.0
FreeSimpleGUI==5.2.0.post1
fsspec==2026.7.0
grpcio==1.83.0
h11==0.16.0
hf-xet==1.6.0
httpcore==1.0.9
httpx==0.28.1
huggingface_hub==1.28.0
hyper-connections==0.4.11
idna==3.19
Jinja2==3.1.6
joblib==1.5.3
kiwisolver==1.5.0
lazy-loader==0.5
librosa==0.11.0
llvmlite==0.49.0
local-attention==1.11.2
Markdown==3.10.3
markdown-it-py==4.2.0
MarkupSafe==3.0.3
matplotlib==3.10.9
mdurl==0.1.2
mpmath==1.3.0
msgpack==1.2.1
networkx==3.4.2
numba==0.67.0
numpy==1.26.4
packaging==26.3
pillow==12.3.0
platformdirs==4.11.3
pooch==1.9.0
praat-parselmouth==0.4.7
protobuf==7.35.1
pycparser==3.0
Pygments==2.21.0
pyparsing==3.3.2
python-dateutil==2.9.0.post0
pyworld==0.3.5
PyYAML==6.0.3
regex==2026.7.19
requests==2.34.2
resampy==0.4.3
rich==15.0.0
safetensors==0.8.0
scikit-learn==1.7.2
scipy==1.15.3
shellingham==1.5.4
six==1.17.0
sounddevice==0.5.6
soundfile==0.14.0
soxr==1.1.0
sympy==1.14.0
tensorboard==2.21.0
tensorboard-data-server==0.7.2
threadpoolctl==3.6.0
tokenizers==0.22.2
torch==2.11.0+cu130
torch-einops-utils==0.1.20
torchaudio==2.11.0+cu130
torchcrepe==0.0.24
torchfcpe==0.0.4
tqdm==4.70.0
transformers==5.15.1
typer==0.27.1
typing_extensions==4.16.0
urllib3==2.7.0
Werkzeug==3.1.8
```

Then download the three pretrained checkpoints (URLs per `ddsp_training`'s
own upstream README, section "2. Configuring the pretrained model" —
verified these match what's actually on disk here, both by directory layout
and, for RMVPE, by the checkpoint's file timestamp matching the release tag
below):

1. **ContentVec** feature encoder — download
   https://huggingface.co/lengyue233/content-vec-best/resolve/main/pytorch_model.bin
   and place it at `ddsp_training/pretrain/contentvec/pytorch_model.bin`
   (~361 MB).
2. **NSF-HiFiGAN** vocoder — download and unzip
   https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.zip,
   then place the checkpoint at `ddsp_training/pretrain/nsf_hifigan/model`
   (~54 MB) and its `config.json` alongside it at
   `ddsp_training/pretrain/nsf_hifigan/config.json`.
3. **RMVPE** pitch extractor — download and unzip
   https://github.com/yxlllc/RMVPE/releases/download/230917/rmvpe.zip into
   `ddsp_training/pretrain/`, producing
   `ddsp_training/pretrain/rmvpe/model.pt` (~351 MB).

`backend/training.py`'s `_check_prereqs()` checks for exactly these three
files before allowing training to start, and the in-app error message
("Missing ddsp_training/pretrain/...") points at whichever is absent.

**Local patch needed** — `ddsp_training/logger/utils.py`'s `DotDict class`
had its `__getattr__` changed from the upstream version:

```python
# Upstream (breaks on Windows):
class DotDict(dict):
    def __getattr__(*args):
        val = dict.get(*args)
        return DotDict(val) if type(val) is dict else val
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

# Patched to:
class DotDict(dict):
    def __getattr__(self, key):
        try:
            val = self[key]
        except KeyError:
            raise AttributeError(key)
        return DotDict(val) if type(val) is dict else val
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__
```

Upstream's version returns `None` for a missing key instead of raising
`AttributeError`. That breaks `pickle`/`copy.deepcopy`, which probe for
optional dunder methods (like `__getstate__`) via `getattr()` and expect an
`AttributeError` when absent — getting `None` back instead makes pickle try
to call it (`None()`), which crashes `ProcessPoolExecutor` on Windows
(`spawn` needs to pickle the config object to send to worker processes).
This is a training-time-only patch to a vendored file (not
`pip`-installed), so it doesn't survive a fresh clone — reapply it if you
re-clone `ddsp_training/` from scratch on Windows.

No other local source changes were found (`git status`/`git diff` inside
`ddsp_training/` show only this file plus an untracked
`pretrain/rmvpe/model.pt` and a deleted `pretrain/rmvpe/.gitignore`
placeholder — both expected once the checkpoint above is in place, not
patches).

**Additional patches needed on a CPU-only machine (macOS, or any Windows/Linux
box without CUDA)** — confirmed by setting this up fresh on a Mac:

- `setuptools<81` in `ddsp_training/venv` — same `pkg_resources` removal issue
  as `rvc_training/`'s (`pip install "setuptools<81"`).
- `encoder/rmvpe/inference.py`'s `torch.load(model_path)` and
  `ddsp/vocoder.py`'s three `torch.load(path)` calls (ContentVec/HuBERT
  loaders) all need `map_location=torch.device("cpu")` added. The pretrained
  checkpoints were saved on a CUDA device; loading them on a CPU-only machine
  without `map_location` raises `RuntimeError: Attempting to deserialize
  object on a CUDA device but torch.cuda.is_available() is False`. Safe on
  every platform (including Windows) since all four call sites immediately
  `.to(device)` the model afterward anyway — this was never exercised on
  Windows only because a real CUDA device was always present there.
- Install `torch`/`torchaudio` **without** the `cu130`/`cu128` index on a
  CPU-only machine (plain `pip install torch torchaudio`) — same as the main
  backend's `setup.sh`.

Do not use models trained to clone a specific named real person without
their consent/license — that's out of scope for this app.

### Seed-VC (zero-shot voice, no training needed)

An alternative engine: clone any voice instantly from one or more short
(1-30s) reference clips, with no training step at all. Uses
[seed-vc-realtime](https://github.com/jiaheguo521/seed-vc-realtime) (a fork
with real-time engineering fixes over the original archived `Plachtaa/
seed-vc`), vendored directly into this repo at `seed-vc-realtime/` — its
source is tracked in git, but its `venv/` and downloaded model checkpoints
are not (same reasoning as `rvc_training/`/`ddsp_training/`: too large,
regenerate locally).

It runs as a **separate subprocess with its own venv** (own pinned
torch/transformers/funasr/modelscope — these would conflict with the main
backend's RVC/DDSP dependencies), talked to over stdin/stdout by
`backend/seedvc_engine/engine.py`. `AudioPipeline` still owns every actual
audio device (mic, virtual mic, monitor) exactly as it does for RVC/DDSP —
the subprocess only does the model math for each audio block.

One-time setup:

```
cd seed-vc-realtime
python -m venv venv
venv\Scripts\activate.bat   # or source venv/bin/activate on macOS/Linux

REM Install torch FIRST, separately, matching your actual hardware -- see
REM the comment at the top of requirements-vertumnus.txt for why.
REM
REM CONFIRMED on the RTX 5060 Ti (Blackwell, sm_120): torch==2.4.0 has NO
REM cu128 wheel at all (that GPU generation postdates it) -- torch==2.11.0
REM does, and a test matmul succeeds with it; the STABLE cu128 line was
REM enough here, unlike the main RVC/DDSP backend which needed the nightly
REM line for the same GPU. Use --index-url, NOT --extra-index-url --
REM --extra-index-url lets pip silently fall back to PyPI's own default
REM CPU-only torch build instead of erroring, which is exactly what happened
REM the first time this was tried (confirmed via torch.version.cuda being
REM None after install despite the command "succeeding"). --index-url
REM excludes that fallback entirely, so a CUDA-incompatible torch version
REM just fails loudly instead of installing a silently-broken CPU build.
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements-vertumnus.txt
```

No model download step needed — `hf_utils.py` pulls the Seed-VC/CosyVoice/
CamPlusPlus checkpoints from Hugging Face automatically on first run
(several hundred MB, needs internet the first time only; cached in
`seed-vc-realtime/checkpoints/` after that).

In the app, under **Zero-shot voice (Seed-VC)**: Browse to one or more
reference clips (pick the button again to add more) and click Load. Giving
2-3 clean clips instead of one genuinely helps — they get concatenated
(with short silence gaps) into one combined reference before use, which
gives the model more phonetic variety to work from than a single short
clip.

**Latency is hardware-dependent and self-adjusting** — `block_time`
defaults to 1.5s on CPU/MPS (needed on Apple Silicon specifically: MPS
inference alone took ~800ms-1s per block during development, and a smaller
block size caused dropped/fragmented audio) versus seed-vc-realtime's own
fast 0.3s default on an actual CUDA device, chosen automatically based on
what `torch.cuda.is_available()` resolves to on the machine actually
running the backend — no manual tuning needed when moving between
machines.

Measured (not estimated) end-to-end latency:
- Apple Silicon (MPS): ~2.5-3.5s.
- RTX 5060 Ti, `block_time=0.3` (the CUDA default): **1.1s**, mean inference
  ~80ms/block, clean audio, zero underruns after the pipeline's initial
  buffer fills.
- RTX 5060 Ti, `block_time=0.15` (manual override): **0.8s**, still clean —
  a real, usable latency win if you want to try it.
- RTX 5060 Ti, `block_time=0.1`: **do not use** — confirmed broken, not
  just slow. At this chunk size the vendored engine's FunASR-based
  streaming VAD gate never reports a detected speech segment (even for
  clearly-voiced audio) and the engine mutes all output until it does, so
  you get total silence. 0.15s is the practical floor for this fork, not a
  tuning knob you can push arbitrarily low.

## 4. Running

Backend:

```
cd backend
source venv/bin/activate   # or venv\Scripts\activate.bat on Windows
python -m server.ws_server
```

This starts the websocket control server on `ws://127.0.0.1:8765` and picks
the compute device automatically — `cuda:0` on Windows with the RTX 5060 Ti,
MPS/CPU on macOS. It never falls back to the Intel iGPU (CUDA can't see it
anyway).

Frontend (separate terminal):

```
cd frontend
npm install
npm run tauri dev
```

First time only: Tauri needs app icons before it can build a bundle —
generate a placeholder set with `npx tauri icon path/to/any-1024x1024.png`
(any square PNG works for local dev/testing).

You can also test the backend headlessly before the frontend exists/works,
using the CLI scripts in `backend/`:

- `python run_passthrough.py` — mic → virtual mic, no processing.
- `python run_rvc_test.py` — mic → RVC conversion → virtual mic.

## 5. Using it in Discord/Zoom/OBS/etc.

1. Start the backend and frontend (or a CLI test script).
2. In the app, set **Input** to your real mic and **Output** to the virtual
   mic device (`CABLE Input` on Windows, `BlackHole 2ch` on macOS) — the UI
   auto-detects and pre-selects it if found.
3. Load a voice model, adjust effects, click **Start**.
4. In Discord/Zoom/WhatsApp/OBS/your game, open audio/microphone settings and
   select the **matching input side** of the virtual device (`CABLE Output`
   on Windows, `BlackHole 2ch` on macOS — same device, the "other end" of the
   virtual cable).
5. Enable the **Monitor** toggle in Vertumnus if you want to hear yourself
   while talking (it does not affect what other apps hear).

## 6. Building a Windows installer

From `frontend/`, with Rust and Node installed on the Windows machine:

```
npm install
npm run tauri build
```

This produces an NSIS installer under `frontend/src-tauri/target/release/bundle/nsis/`.
The bundled app still expects the Python backend to be running separately —
this build produces the frontend shell only; packaging the Python backend
into the installer (e.g. via PyInstaller, invoked as a sidecar binary) is a
follow-up step, not yet wired up.

## 7. Error states

The backend reports structured errors over the websocket
(`{"type": "error", "kind": ..., "message": ...}`) for every failure mode
called out as a hard requirement:

- `model_not_found` — bad `.pth`/`.index` path, or missing `hubert_base.pt`.
- `device_not_found` — invalid/unplugged input, output, or monitor device.
- `virtual_mic_not_installed` — no VB-Cable/BlackHole-like device detected.
- `cuda_unavailable` — CUDA not available to PyTorch (wrong wheel/driver).
- `cuda_kernel_mismatch` — the sm_120 kernel crash; switch to the nightly
  cu128 torch line.

The frontend surfaces each of these as a banner with a specific next step
(see `ERROR_HELP` in `frontend/src/App.tsx`).

## macOS differences (recap)

- No NVIDIA GPU — runs on MPS (Apple Silicon) or CPU, both noticeably slower
  than the RTX 5060 Ti for real-time conversion. Expect to raise `block_time`
  in the voice-load settings for a usable latency/quality tradeoff.
  Practically, mac is a UI/pass-through/DSP dev target — validate real-time
  voice conversion quality and latency on the Windows/RTX 5060 Ti build.
- Virtual mic is BlackHole instead of VB-Cable.
