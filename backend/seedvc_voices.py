"""Named, persisted Seed-VC zero-shot reference voices.

A "voice" here is just a combined reference-audio WAV (see
seedvc_engine.engine.build_combined_reference for the multi-clip
concatenation logic reused here) saved under a user-chosen name, so it can
be picked from a dropdown later instead of re-browsing the same reference
file(s) every time. Deliberately separate from backend/models/ (RVC's own
namespace) rather than folded into it, since a Seed-VC "voice" is a
plain audio clip, not a trained model checkpoint -- mixing the two formats
in one directory/dropdown would be confusing.
"""
from pathlib import Path

VOICES_DIR = Path(__file__).resolve().parent / "seedvc_voices"


def _safe_name(name: str) -> str:
    if not name or any(c in name for c in "/\\.."):
        raise ValueError(f"Invalid voice name: {name!r}")
    return name


def list_seedvc_voices() -> list[str]:
    VOICES_DIR.mkdir(exist_ok=True)
    return sorted(p.stem for p in VOICES_DIR.glob("*.wav"))


def save_seedvc_voice(name: str, source_paths: list[str]) -> None:
    """Builds the combined reference clip from source_paths (same
    concatenation as an ad hoc multi-file load) and saves it permanently
    under this name, overwriting any existing voice with the same name."""
    from seedvc_engine.engine import SeedVCEngineError, build_combined_reference

    name = _safe_name(name)
    VOICES_DIR.mkdir(exist_ok=True)
    combined_path = build_combined_reference(source_paths)
    dest = VOICES_DIR / f"{name}.wav"
    try:
        import shutil

        shutil.copyfile(combined_path, dest)
    finally:
        # build_combined_reference returns the original path unchanged for a
        # single source file -- only clean up if it actually made a temp file
        # (multi-file case), never delete the user's own source recording.
        if len(source_paths) > 1 and combined_path != dest:
            Path(combined_path).unlink(missing_ok=True)


def get_seedvc_voice_path(name: str) -> str:
    name = _safe_name(name)
    path = VOICES_DIR / f"{name}.wav"
    if not path.is_file():
        raise FileNotFoundError(f"No such Seed-VC voice: {name}")
    return str(path)


def delete_seedvc_voice(name: str) -> None:
    name = _safe_name(name)
    path = VOICES_DIR / f"{name}.wav"
    if path.is_file():
        path.unlink()
