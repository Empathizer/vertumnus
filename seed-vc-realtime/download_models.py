"""Pre-download every model Seed-VC needs, with no time limit.

Run from this folder with the venv's Python:
    venv\\Scripts\\python.exe download_models.py      (Windows)
    venv/bin/python download_models.py                (macOS/Linux)

Why: the backend gives seed-vc-realtime a fixed startup window (see
STARTUP_TIMEOUT_S in backend/seedvc_engine/engine.py). On a first run the
engine also has to download ~1.5 GB of models inside that window, which a
slow connection can't do -- so Start fails with "did not start within ...".
Downloading them here first means Start only has to load them from disk.

Fetches exactly what realtime_vc_engine.py loads for the default real-time
config (config_dit_mel_seed_uvit_xlsr_tiny.yml), into the same caches it
reads from (./checkpoints for hf_utils, the default Hugging Face cache for
transformers). Safe to re-run: finished files are skipped and interrupted
downloads resume.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # hf_utils uses ./checkpoints

from hf_utils import load_custom_model_from_hf  # noqa: E402

STEPS = [
    ("Seed-VC real-time model (DiT xlsr tiny)",
     lambda: load_custom_model_from_hf(
         "Plachta/Seed-VC", "DiT_uvit_tat_xlsr_ema.pth",
         "config_dit_mel_seed_uvit_xlsr_tiny.yml")),
    ("CAMPPlus speaker encoder",
     lambda: load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", None)),
    ("HiFT vocoder (CosyVoice-300M)",
     lambda: load_custom_model_from_hf("FunAudioLLM/CosyVoice-300M", "hift.pt", None)),
]


def _xlsr():
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
    Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-xls-r-300m")
    Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m")


STEPS.append(("XLS-R speech encoder (facebook/wav2vec2-xls-r-300m, ~1.2 GB)", _xlsr))


def main() -> int:
    for i, (label, fetch) in enumerate(STEPS, 1):
        print(f"[{i}/{len(STEPS)}] {label} ...", flush=True)
        try:
            fetch()
        except Exception as e:  # network errors etc. -- re-running resumes
            print(f"\nDOWNLOAD FAILED at step {i}: {e}\n"
                  "Check the internet connection and run this script again; "
                  "it resumes where it stopped.")
            return 1
        print(f"[{i}/{len(STEPS)}] done", flush=True)
    print("\nALL SEED-VC MODELS DOWNLOADED - Start in the app will now load from disk.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
