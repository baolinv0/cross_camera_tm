from __future__ import annotations

import argparse
from pathlib import Path

from .common import add_common_arguments, build_source_model, load_tensor, read_json, read_jsonl, resolve_path, run_cli, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate target failure/good, source regression, and target OOD holdouts.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    add_common_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def execute():
        import torch
        from cross_camera_tm.adaptation import TargetAdaptedTM, TargetAdapterTrainer
        from cross_camera_tm.evaluation import AcceptanceCriteria, RegressionEvaluator, evaluate_acceptance
        cfg = read_json(args.config)
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"adapter checkpoint is missing: {args.checkpoint}")
        source, source_hash = build_source_model(cfg, args.config)
        model = TargetAdaptedTM(source)
        trainer = TargetAdapterTrainer(model, source_checkpoint_sha256=source_hash)
        trainer.load_checkpoint(args.checkpoint, expected_source_sha256=source_hash)
        names = {
            "target_failure": "target_failure", "target_good": "target_good",
            "source_regression": "source_regression", "target_ood": "target_ood",
        }
        datasets = {}
        for group, key in names.items():
            manifest = resolve_path(args.config, cfg["manifests"][key])
            rows = []
            for row in read_jsonl(manifest):
                recorded = row.get("provenance", {}).get("source_checkpoint_sha256")
                if recorded is not None and recorded != source_hash:
                    raise ValueError(f"{group} manifest source checkpoint mismatch for {row.get('case_id')}")
                if row.get("provenance", {}).get("used_for_training") or row.get("used_for_training"):
                    raise ValueError(f"evaluation sample was used for training: {row.get('case_id')}")
                image = load_tensor(resolve_path(manifest, row["input_path"]))
                if image.ndim == 3: image = image.unsqueeze(0)
                sample = {"case_id": row.get("case_id"), "input": image, "used_for_training": False,
                          "confidence_weight": float(row.get("confidence_weight", 1.0 if group == "target_failure" else 0.0))}
                face_path = row.get("face_mask_path") or row.get("provenance", {}).get("face_mask_path")
                if face_path:
                    mask = load_tensor(resolve_path(manifest, face_path))
                    sample["face_mask"] = mask.unsqueeze(0) if mask.ndim in (2, 3) and mask.shape[0] != 1 else mask
                rows.append(sample)
            datasets[group] = rows
        report = RegressionEvaluator(source, model).evaluate(datasets)
        acceptance = cfg.get("acceptance", {})
        criteria = AcceptanceCriteria(
            min_failure_severity_improvement=acceptance.get("minimum_failure_severity_improvement", .03),
            max_target_good_ssim_drop=acceptance.get("maximum_good_case_drift", .01),
            max_source_ssim_drop=acceptance.get("maximum_source_drift", .005),
            max_hard_defect_rate_increase=acceptance.get("maximum_hard_defect_rate_increase", 0.),
            max_compound_hard_defect_rate_increase=acceptance.get("maximum_hard_defect_rate_increase", 0.),
            max_adapter_magnitude=acceptance.get("maximum_adapter_magnitude", .2),
        )
        decision = evaluate_acceptance(report, adapter_magnitude=float(model.adapter_magnitude()), criteria=criteria)
        payload = {"source_checkpoint_sha256": source_hash, "report": report,
                   "decision": {"accepted": decision.accepted, "checks": decision.checks, "reasons": decision.reasons},
                   "arbiter_status": cfg.get("independent_arbiter", {}).get("status", "not_configured")}
        write_json(args.output / "evaluation_report.json", payload)
        return {"accepted": decision.accepted, "checks": decision.checks,
                "source_checkpoint_sha256": source_hash}

    return run_cli("evaluate_adapter", args, execute)


if __name__ == "__main__":
    raise SystemExit(main())
