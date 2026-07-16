from __future__ import annotations

import dataclasses
import resource
import time
from collections import defaultdict
from typing import Any, Callable, Iterable, Mapping, Protocol

import torch
from torch import Tensor, nn

from .metrics import ImageMetrics, compute_image_metrics


class IndependentArbiter(Protocol):
    def evaluate(self, baseline: Tensor, adapted: Tensor, context: Mapping[str, Any]) -> Mapping[str, Any]: ...


def _tensor_output(value: Any) -> Tensor:
    if torch.is_tensor(value):
        return value
    if hasattr(value, "output") and torch.is_tensor(value.output):
        return value.output
    if isinstance(value, Mapping) and torch.is_tensor(value.get("output")):
        return value["output"]
    raise TypeError("Model output must be a tensor or contain tensor 'output'.")


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    if not rows:
        return {}
    names = [field.name for field in dataclasses.fields(ImageMetrics)]
    output = {}
    for name in names:
        values = [row[name] for row in rows if row.get(name) is not None]
        output[name] = sum(values) / len(values) if values else None
    return output


def evaluate_regression(
    baseline: Tensor,
    adapted: Tensor,
    *,
    face_mask: Tensor | None = None,
    lpips_model: Callable[[Tensor, Tensor], Tensor] | None = None,
) -> dict[str, Any]:
    base_metrics = compute_image_metrics(baseline, face_mask=face_mask)
    adapted_metrics = compute_image_metrics(adapted, reference=baseline, face_mask=face_mask, lpips_model=lpips_model)
    base = dataclasses.asdict(base_metrics)
    current = dataclasses.asdict(adapted_metrics)
    delta = {key: current[key] - base[key] for key in base if current[key] is not None and base[key] is not None}
    return {"baseline": base, "adapted": current, "delta": delta}


class RegressionEvaluator:
    """Evaluate failure/good/source/OOD sets without training pseudo-GT reuse."""

    REQUIRED_GROUPS = ("target_failure", "target_good", "source_regression", "target_ood")

    def __init__(
        self,
        source_baseline: nn.Module,
        adapted_model: nn.Module,
        *,
        lpips_model: Callable[[Tensor, Tensor], Tensor] | None = None,
        arbiter: IndependentArbiter | None = None,
        device: str | torch.device = "cpu",
        training_case_ids: Iterable[str] | None = None,
    ) -> None:
        self.source_baseline = source_baseline.to(device).eval()
        self.adapted_model = adapted_model.to(device).eval()
        self.lpips_model = lpips_model
        self.arbiter = arbiter
        self.device = torch.device(device)
        self.training_case_ids = {str(item) for item in (training_case_ids or [])}

    def _call_adapted(self, image: Tensor, confidence: Any) -> Tensor:
        try:
            return _tensor_output(self.adapted_model(image, confidence))
        except TypeError:
            return _tensor_output(self.adapted_model(image))

    @torch.no_grad()
    def evaluate(self, datasets: Mapping[str, Iterable[Mapping[str, Any]]]) -> dict[str, Any]:
        missing = set(self.REQUIRED_GROUPS) - set(datasets)
        if missing:
            raise ValueError(f"Missing independent evaluation groups: {sorted(missing)}")
        report: dict[str, Any] = {"groups": {}, "latency_ms": {}, "peak_memory_bytes": 0}
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        for group in self.REQUIRED_GROUPS:
            baseline_rows, routed_rows, active_rows, arbiters = [], [], [], []
            elapsed, count = 0.0, 0
            seen_training_ids: set[str] = set()
            for sample in datasets[group]:
                case_id = str(sample.get("case_id", ""))
                if sample.get("used_for_training") or (case_id and case_id in self.training_case_ids):
                    raise ValueError(f"Evaluation leakage: {sample.get('case_id', 'unknown')} was used for training.")
                image = sample.get("input", sample.get("image"))
                if not torch.is_tensor(image):
                    raise ValueError("Evaluation sample requires input/image tensor.")
                image = image.to(self.device)
                face_mask = sample.get("face_mask")
                face_mask = face_mask.to(self.device) if torch.is_tensor(face_mask) else None
                baseline = _tensor_output(self.source_baseline(image))
                confidence = sample.get("confidence", sample.get("confidence_weight", 1.0 if group == "target_failure" else 0.0))
                start = time.perf_counter()
                routed = self._call_adapted(image, confidence)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                elapsed += time.perf_counter() - start
                active = self._call_adapted(image, 1.0)
                count += image.shape[0]
                baseline_rows.append(dataclasses.asdict(compute_image_metrics(baseline, face_mask=face_mask)))
                routed_rows.append(dataclasses.asdict(compute_image_metrics(routed, reference=baseline, face_mask=face_mask, lpips_model=self.lpips_model)))
                active_rows.append(dataclasses.asdict(compute_image_metrics(active, reference=baseline, face_mask=face_mask, lpips_model=self.lpips_model)))
                if self.arbiter is not None:
                    arbiters.append(dict(self.arbiter.evaluate(baseline, routed, sample)))
            report["groups"][group] = {
                "num_samples": count,
                "baseline": _aggregate(baseline_rows),
                "routed": _aggregate(routed_rows),
                "active_adapter_counterfactual": _aggregate(active_rows),
                "arbiter": arbiters,
            }
            report["latency_ms"][group] = 1000.0 * elapsed / max(count, 1)
        if self.device.type == "cuda":
            report["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated(self.device))
        else:
            # ru_maxrss is KiB on Linux. This is a process-level upper bound,
            # explicitly reported as such rather than silently omitted.
            report["peak_memory_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        report["memory_scope"] = "cuda_max_allocated" if self.device.type == "cuda" else "process_peak_rss"
        return report
