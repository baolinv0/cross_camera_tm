from __future__ import annotations

import argparse
from pathlib import Path

from .common import add_common_arguments, load_tensor, read_json, read_jsonl, resolve_path, run_cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile S24 and iPhone WB+CCM linear-RGB domains.")
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--target-config", type=Path, required=True)
    add_common_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def execute():
        from cross_camera_tm.domain.profiler import TargetDomainProfiler
        source_cfg, target_cfg = read_json(args.source_config), read_json(args.target_config)
        source_manifest = resolve_path(args.source_config, source_cfg["manifest"])
        target_manifest = resolve_path(args.target_config, target_cfg["manifest"])

        def images(manifest: Path):
            rows = read_jsonl(manifest)
            return [load_tensor(resolve_path(manifest, row["input_path"])) for row in rows]

        source_images, target_images = images(source_manifest), images(target_manifest)
        profiler = TargetDomainProfiler(histogram_bins=int(target_cfg.get("histogram_bins", 64)))
        source, target, report = profiler.run(
            source_images, target_images, source_cfg["camera_id"], target_cfg["camera_id"], args.output,
        )
        return {"source_samples": source.num_samples, "target_samples": target.num_samples,
                "shift_types": report["shift_types"]}

    return run_cli("profile_domain", args, execute)


if __name__ == "__main__":
    raise SystemExit(main())

