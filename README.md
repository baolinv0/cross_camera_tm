# Cross-Camera TM Self-Evolution MVP

An offline, no-paired-GT adaptation loop for diagnosing and correcting a narrow
cross-camera tone-mapping failure slice. The source Samsung S24 tone-mapping
baseline stays frozen; only zero-initialized iPhone camera and low-frequency TM
residual adapters are trainable.

Phase 1 is intentionally limited to highlight-safe global or face midtone
underexposure. It does not address color, denoising, multi-frame fusion, RAW
reconstruction, super-resolution, or unrestricted ISP fine-tuning.

This repository contains:

- target-domain profiling and structured TM failure mining;
- lowest-sufficient L1 controllable-TM and L2 reference-TM teachers;
- seven-gate pseudo-GT certification and constrained TM-space projection;
- scene-disjoint data compilation with source replay and target-good anchors;
- bounded, zero-initialized target adapters and confidence fallback;
- independent failure/good/source/OOD evaluation;
- five deterministic CLIs and a synthetic end-to-end canary;
- a Level 3 generative-teacher interface only (no model integration).

The lightweight `capture_pipeline` package is retained as the integration
boundary to the frozen source model. This work builds on
[`baolinv0/modular_neural_isp`](https://github.com/baolinv0/modular_neural_isp).
Large source checkpoints, model weights, camera data, and demo media are not
duplicated here.

## Install

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-cross-camera.txt
```

## Run the synthetic canary

```bash
python -m cross_camera_tm.synthetic_canary \
  --seed 42 \
  --output docs/synthetic_canary_report.json
```

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Production workflow

```bash
python -m cross_camera_tm.cli.profile_domain \
  --source-config configs/source_s24.json \
  --target-config configs/target_iphone.json \
  --output runs/domain_profile

python -m cross_camera_tm.cli.mine_failures \
  --config configs/failure_mining.json \
  --output runs/failures

python -m cross_camera_tm.cli.build_targets \
  --config configs/teacher_generation.json \
  --levels 1 2 \
  --output runs/targets

python -m cross_camera_tm.cli.train_adapter \
  --config configs/train_iphone_adapter.json \
  --output runs/train_adapter

python -m cross_camera_tm.cli.evaluate_adapter \
  --config configs/evaluate_adapter.json \
  --checkpoint runs/train_adapter/best.pt \
  --output runs/evaluation
```

All CLIs support `--dry-run --seed 42`, emit `run_log.json`, and fail explicitly
when required files are missing. Production configs intentionally contain
checkpoint and model-factory placeholders; replace them and provide the source
checkpoint SHA-256 before a real run. Synthetic fallback is disabled in those
configs.

See the [design](docs/cross_camera_tm_design.md),
[experiment protocol](docs/cross_camera_tm_experiment_protocol.md), and
[synthetic canary report](docs/synthetic_canary_report.json).

## Evidence boundary

The repository verifies software behavior with synthetic data only. It does not
establish real S24-to-iPhone improvement. No real S24 checkpoint, iPhone linear
RGB corpus, learned TMQA/VLM arbiter, human A/B study, or Level 3 teacher was
available for this validation.
