from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import traceback
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Validate invocation only; do not load data or models.")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"required config is missing: {source}")
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"config must be a JSON object: {source}")
    return value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"required manifest is missing: {source}")
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"manifest row {line_number} is not an object: {source}")
        rows.append(value)
    if not rows:
        raise ValueError(f"manifest has no samples: {source}")
    return rows


def jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return jsonable(asdict(value))
    try:
        import torch
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu()
            return tensor.item() if tensor.numel() == 1 else tensor.tolist()
    except ImportError:
        pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(jsonable(value), indent=2, sort_keys=True), encoding="utf-8")


def write_jsonl(path: str | Path, rows: list[Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(json.dumps(jsonable(row), sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def resolve_path(config_path: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def load_tensor(path: str | Path):
    import numpy as np
    import torch

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"required image is missing: {source}")
    if source.suffix.lower() == ".pt":
        tensor = torch.load(source, map_location="cpu", weights_only=True)
    elif source.suffix.lower() == ".npy":
        tensor = torch.from_numpy(np.load(source))
    else:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required to load non-.pt/.npy images") from exc
        tensor = torch.from_numpy(np.asarray(Image.open(source).convert("RGB")).copy()).permute(2, 0, 1) / 255.0
    if isinstance(tensor, dict):
        tensor = tensor.get("image")
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"image payload is not a tensor: {source}")
    tensor = tensor.float()
    if tensor.ndim == 3 and tensor.shape[-1] == 3:
        tensor = tensor.permute(2, 0, 1)
    if tensor.ndim not in (2, 3, 4):
        raise ValueError(f"unsupported tensor shape {tuple(tensor.shape)}: {source}")
    return tensor


def run_cli(stage: str, args: argparse.Namespace, runner: Callable[[], dict[str, Any]]) -> int:
    args.output.mkdir(parents=True, exist_ok=True)
    base = {
        "stage": stage,
        "seed": args.seed,
        "dry_run": bool(args.dry_run),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "arguments": vars(args),
    }
    if args.dry_run:
        write_json(args.output / "run_log.json", {**base, "status": "dry_run"})
        return 0
    try:
        from cross_camera_tm.config import set_deterministic_seed
        set_deterministic_seed(args.seed)
        details = runner()
        write_json(args.output / "run_log.json", {**base, "status": "completed", "details": details})
        return 0
    except Exception as exc:
        write_json(args.output / "run_log.json", {
            **base, "status": "failed", "error_type": type(exc).__name__, "error": str(exc),
        })
        print(f"{stage} failed: {exc}", file=sys.stderr)
        if getattr(args, "debug", False):
            traceback.print_exc()
        return 2


def validate_production_source(config: dict[str, Any], config_path: Path) -> tuple[Path, str]:
    source = config.get("source")
    if not isinstance(source, dict):
        raise ValueError("production config requires a source object")
    checkpoint_value = source.get("checkpoint")
    factory = source.get("factory")
    if source.get("require_checkpoint", True) and not checkpoint_value:
        raise ValueError("production config requires source.checkpoint")
    if not factory:
        raise ValueError("production config requires source.factory")
    checkpoint = resolve_path(config_path, checkpoint_value)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"source checkpoint is missing: {checkpoint}")
    expected = source.get("checkpoint_sha256")
    actual = sha256_file(checkpoint)
    if expected and expected != actual:
        raise ValueError(f"source checkpoint SHA-256 mismatch: expected {expected}, got {actual}")
    return checkpoint, actual


def import_symbol(specification: str):
    if ":" not in specification:
        raise ValueError(f"factory must use module:symbol notation: {specification}")
    module_name, symbol_name = specification.split(":", 1)
    return getattr(importlib.import_module(module_name), symbol_name)


def build_source_model(config: dict[str, Any], config_path: Path):
    import torch
    from torch import nn

    checkpoint, checkpoint_hash = validate_production_source(config, config_path)
    source_cfg = config["source"]
    factory = import_symbol(source_cfg["factory"])
    model = factory(**source_cfg.get("factory_kwargs", {}))
    if not isinstance(model, nn.Module):
        raise TypeError("source.factory must return torch.nn.Module")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        state = payload.get("source_state_dict", payload.get("model_state_dict", payload.get("state_dict", payload)))
    else:
        state = payload
    if not isinstance(state, dict):
        raise ValueError("source checkpoint does not contain a state dict")
    model.load_state_dict(state, strict=bool(source_cfg.get("strict", True)))
    model.eval()
    return model, checkpoint_hash
