from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .manifest import json_safe, save_jsonl


OUTPUT_NAMES = (
    "train_manifest",
    "val_manifest",
    "target_failure_test",
    "target_good_test",
    "source_regression_test",
    "ood_test",
)


def _row(sample: Any) -> dict[str, Any]:
    row = json_safe(sample)
    if not isinstance(row, dict):
        raise TypeError("Training samples must be dataclasses or mappings.")
    row.setdefault("provenance", {})
    return row


def _scene_group(row: Mapping[str, Any]) -> str:
    provenance = row.get("provenance") or {}
    scene = provenance.get("scene_group_id", provenance.get("scene_id"))
    if not scene:
        scene = row.get("scene_group_id") or row.get("case_id")
    if not scene:
        raise ValueError("Every sample requires scene_group_id/scene_id or case_id for leakage-safe splitting.")
    return str(scene)


def _stable_unit(scene: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{scene}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def _category(row: Mapping[str, Any]) -> str:
    if bool(row.get("is_ood")):
        return "ood"
    if bool(row.get("is_source_replay")):
        return "source"
    if bool(row.get("is_target_good_anchor")):
        return "target_good"
    return "target_failure"


class DataCompiler:
    """Compile globally scene-disjoint training, validation, and holdouts."""

    def __init__(self, *, seed: int = 0, validation_fraction: float = 0.15, test_fraction: float = 0.2) -> None:
        if validation_fraction < 0 or test_fraction < 0 or validation_fraction + test_fraction >= 1:
            raise ValueError("validation_fraction and test_fraction must be non-negative and sum to less than one.")
        self.seed = int(seed)
        self.validation_fraction = float(validation_fraction)
        self.test_fraction = float(test_fraction)

    def _assign_scene(self, scene: str, categories: set[str], explicit: str | None) -> str:
        if explicit:
            allowed = set(OUTPUT_NAMES) | {"train", "val"}
            if explicit not in allowed:
                raise ValueError(f"Unsupported explicit partition '{explicit}'.")
            return {"train": "train_manifest", "val": "val_manifest"}.get(explicit, explicit)
        value = _stable_unit(scene, self.seed)
        # OOD never participates in optimization. Other categories receive a
        # category-specific holdout while preserving a single global assignment.
        if "ood" in categories:
            return "ood_test"
        if value < self.test_fraction:
            if "source" in categories:
                return "source_regression_test"
            if "target_good" in categories:
                return "target_good_test"
            return "target_failure_test"
        if value < self.test_fraction + self.validation_fraction:
            return "val_manifest"
        return "train_manifest"

    def compile(
        self,
        samples: Iterable[Any] | None = None,
        output_dir: str | Path | None = None,
        **components: Iterable[Any],
    ) -> dict[str, list[dict[str, Any]]]:
        combined = list(samples or [])
        supported = {
            "certified_targets",
            "preference_pairs",
            "target_good_anchors",
            "source_replay_samples",
            "source_replay",
            "ood_samples",
        }
        unknown = set(components) - supported
        if unknown:
            raise TypeError(f"Unsupported compiler components: {sorted(unknown)}")
        for values in components.values():
            combined.extend(values)
        rows = [_row(sample) for sample in combined]
        by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            scene = _scene_group(row)
            row["provenance"] = dict(row["provenance"])
            row["provenance"]["scene_group_id"] = scene
            by_scene[scene].append(row)

        outputs: dict[str, list[dict[str, Any]]] = {name: [] for name in OUTPUT_NAMES}
        assignments: dict[str, str] = {}
        for scene in sorted(by_scene):
            scene_rows = by_scene[scene]
            categories = {_category(row) for row in scene_rows}
            if "ood" in categories and len(categories) != 1:
                raise ValueError(f"OOD scene {scene} cannot be mixed with trainable/regression categories.")
            explicit_values = {
                str(row["provenance"].get("partition", row["provenance"].get("split")))
                for row in scene_rows
                if row["provenance"].get("partition", row["provenance"].get("split")) is not None
            }
            if len(explicit_values) > 1:
                raise ValueError(f"Scene {scene} has conflicting explicit partitions: {sorted(explicit_values)}")
            partition = self._assign_scene(scene, categories, next(iter(explicit_values), None))
            if "ood" in categories and partition != "ood_test":
                raise ValueError(f"OOD scene {scene} must be isolated in ood_test.")
            assignments[scene] = partition
            outputs[partition].extend(scene_rows)

        # A scene may only occur in one output, including explicit partitions.
        observed: dict[str, str] = {}
        for partition, partition_rows in outputs.items():
            for row in partition_rows:
                scene = _scene_group(row)
                if scene in observed and observed[scene] != partition:
                    raise RuntimeError(f"Scene leakage: {scene} in {observed[scene]} and {partition}.")
                observed[scene] = partition

        if output_dir is not None:
            root = Path(output_dir)
            root.mkdir(parents=True, exist_ok=True)
            for name, partition_rows in outputs.items():
                save_jsonl(root / f"{name}.jsonl", partition_rows)
        return outputs

    compile_dataset = compile
    compile_manifests = compile


TrainingDataCompiler = DataCompiler
