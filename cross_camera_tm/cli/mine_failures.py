from __future__ import annotations

import argparse
from pathlib import Path

from .common import add_common_arguments, jsonable, load_tensor, read_json, read_jsonl, resolve_path, run_cli, write_json, write_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mine structured TM failures from target baseline outputs.")
    parser.add_argument("--config", type=Path, required=True)
    add_common_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def execute():
        from cross_camera_tm.diagnosis.failure_miner import TMFailureMiner
        from cross_camera_tm.diagnosis.slice_miner import FailureSliceMiner
        cfg = read_json(args.config)
        manifest = resolve_path(args.config, cfg["manifest"])
        miner = TMFailureMiner(**cfg.get("thresholds", {}))
        cases = []
        for index, row in enumerate(read_jsonl(manifest)):
            for required in ("case_id", "camera_id", "input_path", "baseline_path", "scene_group_id"):
                if required not in row:
                    raise ValueError(f"sample {index} is missing required field: {required}")
            baseline = load_tensor(resolve_path(manifest, row["baseline_path"]))
            face_mask = load_tensor(resolve_path(manifest, row["face_mask_path"])) if row.get("face_mask_path") else None
            mined = miner.mine(
                baseline, case_id=row["case_id"], camera_id=row["camera_id"],
                input_path=str(resolve_path(manifest, row["input_path"])),
                baseline_path=str(resolve_path(manifest, row["baseline_path"])), face_mask=face_mask,
                structured_iqa=row.get("structured_iqa"), domain_severity=row.get("domain_severity", "unknown"),
            )
            for case in mined:
                case.diagnostics["scene_group_id"] = row["scene_group_id"]
                if row.get("partition"):
                    case.diagnostics["partition"] = row["partition"]
                if row.get("face_mask_path"):
                    case.diagnostics["face_mask_path"] = str(resolve_path(manifest, row["face_mask_path"]))
            cases.extend(mined)
        slices = FailureSliceMiner().group(cases)
        write_jsonl(args.output / "failure_cases.jsonl", [jsonable(case) for case in cases])
        write_json(args.output / "failure_slice_summary.json", {"num_cases": len(cases), "slices": slices})
        return {"input_samples": len(read_jsonl(manifest)), "failure_cases": len(cases), "slices": len(slices)}

    return run_cli("mine_failures", args, execute)


if __name__ == "__main__":
    raise SystemExit(main())
