from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProvenanceGuess:
    project_id: str
    model_version: str
    discipline: str
    matched: bool


def parse_filename(filename: str) -> ProvenanceGuess:
    """
    Parses the {PROJECT}_{VERSION}_{DISCIPLINE}.ifc naming convention,
    e.g. FG_Y26_AR.ifc -> project=FG, version=Y26, discipline=AR.

    Falls back to a best-effort guess (filename stem as model_version)
    when the filename doesn't have exactly three underscore-separated
    segments, so the UI always has something to pre-fill.
    """
    stem = Path(filename).stem
    parts = stem.split("_")

    if len(parts) == 3 and all(parts):
        project_id, model_version, discipline = parts
        return ProvenanceGuess(
            project_id=project_id,
            model_version=model_version,
            discipline=discipline,
            matched=True,
        )

    return ProvenanceGuess(
        project_id="",
        model_version=stem,
        discipline="",
        matched=False,
    )
