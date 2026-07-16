from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from ..types import FailureCase


class FailureSliceMiner:
    FIELDS = ("camera_id", "issue_type", "face_present", "highlight_safe",
              "scene_brightness_bin", "dynamic_range_bin", "domain_severity")

    def group(self, cases: Iterable[FailureCase]) -> list[dict]:
        groups: dict[tuple, list[FailureCase]] = defaultdict(list)
        for case in cases:
            d = case.diagnostics
            key = (case.camera_id, case.issue_type, bool(d.get("face_present")), case.highlight_safe,
                   d.get("scene_brightness_bin", "unknown"), d.get("dynamic_range_bin", "unknown"),
                   d.get("domain_severity", "unknown"))
            groups[key].append(case)
        result = []
        for key, values in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
            item = dict(zip(self.FIELDS, key))
            item.update({"slice_id": "|".join(map(str, key)), "count": len(values),
                         "mean_severity": sum(v.severity for v in values) / len(values),
                         "mean_confidence": sum(v.confidence for v in values) / len(values),
                         "case_ids": [v.case_id for v in values]})
            result.append(item)
        return result

    mine = group


SliceMiner = FailureSliceMiner
