# Cross-Camera TM Self-Evolution MVP — Design

## Scope and frozen question

This package tests one narrow claim: a Samsung S24 tone-mapping source model may produce an iPhone-specific slice in which global or face midtones are too dark while highlights remain safe. The target camera has no paired GT. Phase 1 does not address RAW Bayer mapping, color correction, denoising, multi-frame HDR, super-resolution, or unrestricted ISP fine-tuning.

The inputs are assumed to be linear RGB after BLC, WB, and CCM. The source model remains frozen. Only `TargetCameraAdapter` and `TargetTMResidualAdapter` are trainable.

## Closed loop

```text
S24 paired training → frozen source TM
                          ↓
iPhone unlabeled linear RGB → source inference
                          ↓
structured TM diagnosis → stable eligible failure slice
                          ↓
L1 controllable TM → certify/project ── success ──┐
          │ insufficient                           │
          ↓                                        │
L2 reference TM → certify/project ─────────────────┤
                                                   ↓
scene-disjoint compiler → adapter-only training → independent holdouts
```

## Diagnosis is not supervision

诊断与训练严格分离：诊断回答问题是什么、在哪里、是否属于 TM，以及最低教师等级。

The failure miner records issue type, affected region, severity, confidence, hard defects, highlight safety, likely module, and recommended teacher level. An overall IQA score cannot authorize a pixel loss. Pixel targets enter training only through a `CertificationResult` and a `ProjectedTarget`; rejected or diagnostic-only samples contribute no pixel gradient.

Phase-1 eligibility is deliberately strict:

- issue is `global_underexposure` or `face_underexposure`;
- `highlight_safe == true`;
- `hard_defects` is empty;
- likely module is tone mapping.

Face masks use a single-channel B1HW contract and are propagated through diagnosis, teacher scoring, projection protection, certification, and evaluation. Missing masks are explicit; they are not silently replaced with an all-image face.

## Lowest Sufficient Teacher

The router enforces **Lowest Sufficient Teacher** semantics per case. It generates and certifies L1 candidates first. L2 is called only when no L1 candidate is accepted. L3 is an interface-only future extension and is never invoked in this MVP. This avoids conflicting targets and prevents a more expressive teacher from becoming the default.

L1 searches configured alpha/strength values while balancing issue improvement, highlight safety, chroma stability, and minimal change from the source output. L2 is an interpretable DRIFT-style anchor with synthetic exposures, normalized fusion weights, a monotone global curve, highlight roll-off, shadow/midtone control, optional low-frequency local contrast, and chroma preservation. It emits tone-only and tone-plus-local variants together with replayable intermediate assets.

## Certification and legal TM projection

Every candidate passes seven gates: issue improvement, hard defects, fidelity, input support, TM feasibility, domain compatibility, and slice learnability. Normal tone changes are separated from structure changes by tone-invariant edge/detail checks. Input regions with clipped highlights or unsupported deep shadows cannot receive high-confidence recovery claims.

The projector estimates `g(x)=L_teacher/(L_baseline+eps)` and constrains gain range, spatial smoothness, edges, highlights, shadows, monotonicity, chroma, and mask boundaries. Low projection error routes to pixel supervision; moderate error routes to preference; severe mismatch is rejected.

## Adapter and fallback contract

```text
F_target(X) = F_source(A_target(X)) + R_target(X)
```

Both adapters are zero-initialized, bounded, and low-frequency. Confidence gating is outside the source model. Zero or insufficient confidence returns the exact source baseline. The residual path is not permitted to synthesize high-frequency texture. Source parameters are frozen and excluded from the optimizer.

## Lineage and baseline identity

Every sample carries `scene_group_id`, camera, failure slice, teacher level, confidence, supervision type, and provenance. Dataset compilation asserts that no scene group appears across train, validation, and any test holdout. Source checkpoint SHA-256 is written into teacher, training, and evaluation artifacts and checked before loading an adapter checkpoint. A mismatch is a hard error.

## Known limitations

- No real S24 checkpoint or iPhone linear-RGB corpus is included.
- No real Qwen-TMQA/VLM or independent learned arbiter is connected.
- Face/sky masks must be supplied by an external detector.
- LPIPS may fall back to a documented preservation proxy when unavailable.
- L2 follows DRIFT principles but is not a paper-exact reproduction.
- L3 is protocol/data structure only.
- Thresholds and confidence routing are not calibrated on real cameras.
