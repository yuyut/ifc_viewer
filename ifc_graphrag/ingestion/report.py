from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class IngestionReport:
    source_file: str = ""
    project_id: str = ""
    model_version: str = ""
    discipline: str = ""
    objects_parsed: int = 0
    objects_imported: int = 0
    objects_skipped: int = 0
    relationships_parsed: int = 0
    relationships_imported: int = 0
    relationships_skipped: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
