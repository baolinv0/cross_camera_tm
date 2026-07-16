from __future__ import annotations

import dataclasses
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclasses.dataclass(frozen=True)
class LineageRecord:
    artifact_id: str
    artifact_type: str
    path: str
    sha256: str | None
    parents: list[str]
    config: dict[str, Any]
    metadata: dict[str, Any]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def create(
        cls,
        artifact_id: str,
        artifact_type: str,
        path: str | Path,
        *,
        parents: list[str] | None = None,
        config: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        hash_file: bool = True,
    ) -> "LineageRecord":
        target = Path(path)
        return cls(
            artifact_id=artifact_id,
            artifact_type=artifact_type,
            path=str(target),
            sha256=sha256_file(target) if hash_file and target.is_file() else None,
            parents=list(parents or []),
            config=dict(config or {}),
            metadata=dict(metadata or {}),
            created_at=datetime.now(timezone.utc).isoformat(),
        )


class LineageRegistry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, record: LineageRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dataclasses.asdict(record), ensure_ascii=False, sort_keys=True) + "\n")

    def load(self) -> list[LineageRecord]:
        if not self.path.exists():
            return []
        records = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    records.append(LineageRecord(**json.loads(line)))
                except (json.JSONDecodeError, TypeError) as exc:
                    raise ValueError(f"Invalid lineage record at line {line_number}: {exc}") from exc
        return records

    def verify(self) -> list[str]:
        errors = []
        for record in self.load():
            if record.sha256 is None:
                continue
            path = Path(record.path)
            if not path.is_file():
                errors.append(f"missing:{record.artifact_id}")
            elif sha256_file(path) != record.sha256:
                errors.append(f"hash_mismatch:{record.artifact_id}")
        return errors
