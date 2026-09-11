"""Discovers user-supplied voice models dropped into backend/models/.

RVC: a flat {name}.pth (+ optional same-stem {name}.index retrieval file).
(DDSP-SVC support was removed -- its output quality had a confirmed ceiling
in real-world testing across every tuning setting tried, and Seed-VC now
covers the "no training needed" niche it used to fill better anyway.)

No models are bundled with this app -- only user's own/licensed/trained files.
"""
from dataclasses import dataclass
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"


@dataclass
class VoiceModelInfo:
    name: str
    engine: str  # "rvc"
    pth_path: str
    index_path: str | None


def list_voice_models() -> list[VoiceModelInfo]:
    MODELS_DIR.mkdir(exist_ok=True)
    models = []
    for pth in sorted(MODELS_DIR.glob("*.pth")):
        index = MODELS_DIR / f"{pth.stem}.index"
        models.append(
            VoiceModelInfo(
                name=pth.stem,
                engine="rvc",
                pth_path=str(pth),
                index_path=str(index) if index.is_file() else None,
            )
        )
    return models
