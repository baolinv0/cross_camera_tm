from __future__ import annotations

import argparse
from pathlib import Path

from .common import (
    add_common_arguments, import_symbol, jsonable, load_tensor, read_json, read_jsonl,
    resolve_path, run_cli, validate_production_source, write_jsonl,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and certify L1/L2 TM pseudo-targets.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--levels", type=int, nargs="+", choices=(1, 2), default=(1, 2))
    add_common_arguments(parser)
    return parser


def _failure(row):
    from cross_camera_tm.types import FailureCase
    fields = FailureCase.__dataclass_fields__
    return FailureCase(**{name: row[name] for name in fields})


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def execute():
        import torch
        from cross_camera_tm.certification import PseudoGTCertifier, TMSpaceProjector
        from cross_camera_tm.data import DataCompiler
        from cross_camera_tm.teachers import Level1CandidateGenerator, Level2ReferenceTM, LowestSufficientTeacherRouter
        from cross_camera_tm.types import TrainingSample

        cfg = read_json(args.config)
        _, source_hash = validate_production_source(cfg, args.config)
        failure_manifest = resolve_path(args.config, cfg["failure_manifest"])
        level1_cfg = cfg.get("level1", {})
        if 1 in args.levels:
            factory_spec = level1_cfg.get("factory")
            if not factory_spec or factory_spec == "REPLACE_WITH_PROJECT_CONTROLLABLE_TM_FACTORY":
                raise ValueError("production target generation requires an explicit level1.factory")
            controllable = import_symbol(factory_spec)(**level1_cfg.get("factory_kwargs", {}))
            level1 = Level1CandidateGenerator(controllable, level1_cfg.get("alphas"))
        else:
            level1 = None
        level2_cfg = cfg.get("level2", {})
        level2 = Level2ReferenceTM(level2_cfg.get("exposure_ev", (-1, 0, 1)), level2_cfg.get("parameter_bank")) if 2 in args.levels else None
        cert_cfg = cfg.get("certification", {})
        certifier = PseudoGTCertifier(
            min_improvement=cert_cfg.get("min_issue_improvement", .03),
            max_new_clipping=cert_cfg.get("max_clipping_increase", .01),
        )
        projector = TMSpaceProjector(
            pixel_error_threshold=cert_cfg.get("pixel_projection_error", .08),
            preference_error_threshold=cert_cfg.get("preference_projection_error", .18),
        )
        router = LowestSufficientTeacherRouter(
            {level: generator for level, generator in ((1, level1), (2, level2)) if generator is not None}, certifier,
        )
        asset_dir = args.output / "candidate_assets"
        asset_dir.mkdir(parents=True, exist_ok=True)
        certification_rows, pixels, preferences, rejected, training = [], [], [], [], []
        anchor_rows = []
        for row in read_jsonl(failure_manifest):
            failure = _failure(row)
            if not failure.diagnostics.get("phase1_eligible", False):
                rejected.append({"case_id": failure.case_id, "reason": "not_phase1_eligible"})
                continue
            baseline = load_tensor(failure.baseline_path)
            face_path = failure.diagnostics.get("face_mask_path")
            face_mask = load_tensor(face_path) if face_path else None
            candidate, result, trace = router.route(baseline, failure, levels=args.levels, face_mask=face_mask)
            for trace_index, item in enumerate(trace):
                trace_candidate = item["candidate"]
                trace_result = item["certification"]
                certification_rows.append({
                    "case_id": failure.case_id, "candidate_id": trace_candidate.candidate_id,
                    "teacher_level": trace_candidate.teacher_level, "result": jsonable(trace_result),
                    "source_checkpoint_sha256": source_hash,
                })
                if trace_candidate.teacher_level == 2:
                    assets = {}
                    for name in ("fusion_weights", "tone_curve", "local_gain_map", "highlight_mask"):
                        value = trace_candidate.parameters.get(name)
                        if torch.is_tensor(value):
                            path = asset_dir / f"{failure.case_id.replace(':', '_')}_{trace_index}_{name}.pt"
                            torch.save(value.detach().cpu(), path)
                            assets[name] = str(path)
                    anchor_rows.append({
                        "candidate_id": trace_candidate.candidate_id,
                        "parameters": {k: jsonable(v) for k, v in trace_candidate.parameters.items() if not torch.is_tensor(v)},
                        "assets": assets, "objective_metrics": trace_candidate.issue_metrics,
                        "safety_metrics": trace_candidate.safety_metrics,
                    })
            if candidate is None or result is None:
                rejected.append({"case_id": failure.case_id, "reason": "no_certified_candidate"})
                continue
            projected = projector.project(baseline, candidate.image, {"face": face_mask} if face_mask is not None else None)
            route = projector.route(projected.projection_error, projected.feasibility_score)
            stem = failure.case_id.replace(":", "_")
            target_path = asset_dir / f"{stem}_projected.pt"
            gain_path = asset_dir / f"{stem}_gain.pt"
            torch.save(projected.image.detach().cpu(), target_path)
            torch.save(projected.gain_map.detach().cpu(), gain_path)
            accepted = {
                "case_id": failure.case_id, "candidate_id": candidate.candidate_id,
                "teacher_level": candidate.teacher_level, "supervision_type": route,
                "confidence_weight": result.confidence_weight, "target_path": str(target_path),
                "gain_map_path": str(gain_path), "projection_error": projected.projection_error,
                "source_checkpoint_sha256": source_hash,
            }
            if route == "pixel": pixels.append(accepted)
            elif route == "preference": preferences.append(accepted)
            else:
                rejected.append({**accepted, "reason": "projection_reject"})
                continue
            training.append(TrainingSample(
                case_id=failure.case_id, camera_id=failure.camera_id, input_path=failure.input_path,
                baseline_path=failure.baseline_path, target_path=str(target_path), teacher_level=candidate.teacher_level,
                failure_slice=failure.issue_type, supervision_type=route,
                confidence_weight=result.confidence_weight, is_source_replay=False,
                is_target_good_anchor=False, is_ood=False,
                provenance={"scene_group_id": failure.diagnostics["scene_group_id"],
                            "partition": failure.diagnostics.get("partition"),
                            "candidate_id": candidate.candidate_id, "source_checkpoint_sha256": source_hash},
            ))
        write_jsonl(args.output / "certification_results.jsonl", certification_rows)
        write_jsonl(args.output / "accepted_pixel_targets.jsonl", pixels)
        write_jsonl(args.output / "accepted_preference_pairs.jsonl", preferences)
        write_jsonl(args.output / "rejected_candidates.jsonl", rejected)
        write_jsonl(args.output / "anchor_manifest.jsonl", anchor_rows)

        compiler_inputs = cfg.get("compiler_inputs", {})
        for required in ("target_failure_holdout", "target_good", "source_replay", "ood"):
            if required not in compiler_inputs:
                raise ValueError(f"compiler_inputs.{required} is required to build all four training/evaluation components")
            training.extend(read_jsonl(resolve_path(args.config, compiler_inputs[required])))
        outputs = DataCompiler(seed=args.seed).compile(training, args.output)
        return {"pixel_targets": len(pixels), "preference_pairs": len(preferences),
                "rejected": len(rejected), "partition_sizes": {key: len(value) for key, value in outputs.items()},
                "source_checkpoint_sha256": source_hash}

    return run_cli("build_targets", args, execute)


if __name__ == "__main__":
    raise SystemExit(main())
