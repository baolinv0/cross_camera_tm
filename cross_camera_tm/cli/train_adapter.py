from __future__ import annotations

import argparse
from pathlib import Path

from .common import add_common_arguments, build_source_model, load_tensor, read_json, read_jsonl, resolve_path, run_cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train only the target camera and TM residual adapters.")
    parser.add_argument("--config", type=Path, required=True)
    add_common_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def execute():
        import torch
        from cross_camera_tm.adaptation import TargetAdaptedTM, TargetAdapterTrainer
        cfg = read_json(args.config)
        source, source_hash = build_source_model(cfg, args.config)
        model = TargetAdaptedTM(source)
        trainer = TargetAdapterTrainer(
            model, learning_rate=float(cfg.get("learning_rate", 1e-3)),
            loss_weights=cfg.get("loss_weights"), source_checkpoint_sha256=source_hash,
            baseline_identity={"checkpoint_sha256": source_hash},
        )
        train_manifest = resolve_path(args.config, cfg["train_manifest"])
        val_manifest = resolve_path(args.config, cfg["val_manifest"])
        train_rows, val_rows = read_jsonl(train_manifest), read_jsonl(val_manifest)
        for manifest_name, rows in (("train", train_rows), ("val", val_rows)):
            for row in rows:
                recorded = row.get("provenance", {}).get("source_checkpoint_sha256")
                if recorded is not None and recorded != source_hash:
                    raise ValueError(f"{manifest_name} manifest source checkpoint mismatch for {row.get('case_id')}")

        def batch(row, manifest):
            image = load_tensor(resolve_path(manifest, row["input_path"]))
            if image.ndim == 3: image = image.unsqueeze(0)
            result = {
                "input": image, "confidence_weight": float(row["confidence_weight"]),
                "supervision_type": row["supervision_type"],
                "is_source_replay": [bool(row.get("is_source_replay"))],
                "is_target_good_anchor": [bool(row.get("is_target_good_anchor"))],
            }
            if row.get("target_path"):
                target = load_tensor(resolve_path(manifest, row["target_path"]))
                result["target" if row["supervision_type"] == "pixel" else "preferred"] = target.unsqueeze(0) if target.ndim == 3 else target
            return result

        history = []
        for epoch in range(int(cfg.get("epochs", 1))):
            total = 0.0
            for row in train_rows:
                total += trainer.train_step(batch(row, train_manifest))["total"]
            # Validation is baseline-preservation plus reconstruction, without optimizer updates.
            with torch.no_grad():
                validation = sum(float(trainer.compute_losses(batch(row, val_manifest))["total"]) for row in val_rows) / len(val_rows)
            trainer.remember_best(validation)
            trainer.save_checkpoint(args.output / "last.pt", extra_metadata={"epoch": epoch, "validation": validation})
            history.append({"epoch": epoch, "train_loss": total / len(train_rows), "validation_loss": validation})
        trainer.rollback_best()
        trainer.save_checkpoint(args.output / "best.pt", extra_metadata={"history": history})
        from .common import write_json
        write_json(args.output / "training_history.json", history)
        return {"epochs": len(history), "train_samples": len(train_rows), "val_samples": len(val_rows),
                "best_metric": trainer.best_metric, "source_checkpoint_sha256": source_hash,
                "adapter_magnitude": float(model.adapter_magnitude().detach())}

    return run_cli("train_adapter", args, execute)


if __name__ == "__main__":
    raise SystemExit(main())
