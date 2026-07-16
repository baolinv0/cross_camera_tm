# Cross-Camera TM Experiment Protocol

## Evidence status

The repository validates software behavior with synthetic linear-RGB canaries. **真实 S24 checkpoint、真实 iPhone linear RGB 和真实 cross-camera performance 均未验证。** Synthetic success is not evidence that a product-camera failure exists or improves in deployment.

## Frozen population and split

Acquire source S24 and target iPhone samples after BLC/WB/CCM. Freeze the source checkpoint before target inspection. Assign a stable `scene_group_id` before mining; bursts, crops, alpha variants, and teacher variants from the same capture inherit the same group. Split by group, not by image. The following sets must be globally disjoint:

1. target training pseudo-target/preference/good-anchor scenes;
2. validation scenes;
3. target failure holdout;
4. target good-case holdout;
5. S24 source regression holdout;
6. target OOD holdout.

Record a source checkpoint SHA-256 in baseline inference, target construction, adapter training, and evaluation. Any mismatch invalidates the run.

## Sequential commands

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

Add `--dry-run --seed 42` to validate an invocation without reading data or loading a model. Non-dry execution treats every missing/corrupt sample as an error; there is no silent skip.

## Acceptance decision

The terminal decision uses four never-trained holdouts. Report routed output and active-adapter counterfactual separately so confidence fallback cannot conceal a harmful adapter.

- Target failure severity and global/face luminance improve materially.
- Target good cases and S24 source do not regress beyond frozen thresholds.
- Composite hard-defect rate (clipping, crushing, halo, banding, chroma) does not increase.
- Adapter residual magnitude remains bounded.
- Latency and peak memory are reported.

The independent arbiter must not be the same pseudo-target scorer. Until a real arbiter is configured, its output is labeled proxy-only and cannot support a product conclusion.

## Verified vs 未验证

Verified by the synthetic canary: exposure-shift profiling, underexposure mining, L1/L2 escalation behavior, unsafe-candidate rejection, projection routing, adapter gradients, source freezing, confidence fallback, scene-disjoint compilation, and metric/acceptance plumbing.

未验证: real-camera failure prevalence, human perceptual preference, real IQA/VLM calibration, real face-mask quality, real S24 non-regression, iPhone OOD robustness, and Level 3.

## Next decisive experiment

在真实 S24 baseline checkpoint 和一组 iPhone 无 GT linear RGB 上，验证高光安全但中间调偏暗 failure slice，并确认 L1/L2 伪监督能否在未参与训练的 iPhone holdout 上产生稳定改善。
