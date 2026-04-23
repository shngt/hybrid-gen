# Intervention Plan Report
**Date:** 2026-04-20

---

## (a) Phase 1 — Kill Confirmation

Jobs 670146 (`sdf_repro`), 670147 (`sdf_ld32_repro`), 670148 (`both_repro`) cancelled via `scancel`. All three entered COMPLETING state immediately.

Job 670151 (`pc_repro`) is **still RUNNING** and untouched.

Other user jobs present and untouched: 671798, 671799 (`joint_rep`, PENDING), 671430 (`pcae`, RUNNING).

---

## (b) Phase 2 — Normalization and Point-Sampling Verification

### Code findings

**Normalization (`preprocess_shapenet.py`, line 62–66):**
```python
# Box-normalize to [-0.9, 0.9]^3
shifts = (vw.max(axis=0) + vw.min(axis=0)) / 2
vw -= shifts
scale = (1.0 / np.abs(vw).max()) * 0.99
vw = (vw * scale).astype(np.float32)
```
Shapes are **box-normalized**: the maximum absolute coordinate in any axis is 0.99. The shape is centered and scaled to fit in `[-0.99, 0.99]³`.

**Vol points (`preprocess_shapenet.py`, line 77):**
```python
vol_points = (np.random.rand(N_VOL, 3) * 2 - 1).astype(np.float32)
```
Vol points are sampled **uniformly in `[-1, 1]³`** (not a sphere). N_VOL = 250,000 per shape.

The dataset loader (`shapenet.py:88–111`) then balanced-samples 512 inside (SDF < 0) and 512 outside (SDF ≥ 0) vol points per shape per training step, concatenated with 1024 near-surface points.

### Batch statistics (20 shapes × 1024 vol_points)

**Query point norms:**
```
max norm:   1.689  (~√3 ≈ 1.732, consistent with [-1,1]³ corners)
mean norm:  0.708
[0.000, 0.338):  3888  (19.0%)
[0.338, 0.675):  6156  (30.1%)
[0.675, 1.013):  5681  (27.7%)
[1.013, 1.351):  3995  (19.5%)
[1.351, 1.689):   760   (3.7%)   ← far-outside region
```

**Target SDF values (vol_points):**
```
max |SDF|:   1.346
mean |SDF|:  0.291
[-0.181, 0.125):  10874  (53.1%)   ← near-surface / interior
[ 0.125, 0.430):   2928  (14.3%)
[ 0.430, 0.735):   3785  (18.5%)   ← large values
[ 0.735, 1.041):   2505  (12.2%)
[ 1.041, 1.346):    388   (1.9%)   ← very large values

Fraction with |SDF| < 0.1:  0.516
```

**Surface point norms:**
```
max:  1.133   (surface points reach near-corners of the ~[-0.99,0.99]³ box)
mean: 0.541
```

### Verdict on the collaborator's claim

| Claim | Actual | Status |
|-------|--------|--------|
| "Sphere normalization (shape radius ≤ 1)" | **Box normalization** (max axis coordinate = 0.99) | ❌ Wrong |
| "Vol points from sphere of radius √3" | **Uniform in `[-1,1]³` box**, max norm ≈ √3 | ❌ Wrong in form |
| Large target SDF values | Max SDF = 1.35, 32.7% of points have \|SDF\| > 0.43 | ✅ Confirmed |

**The normalization type is already box, not sphere.** The collaborator has the two conventions reversed. The intuition behind the concern — that many query points are far from the shape and produce large SDF values — is confirmed by the batch statistics. But the mechanism (sphere → box mismatch) does not exist.

### ⚠ STOP: Intervention C cannot be executed as specified

Intervention C says "switch normalization mode from sphere to box." The code is **already box-normalized**. This intervention would be a no-op. Per the plan instructions, execution of Phase 3 is paused pending redesign of Intervention C.

---

## (c) Phase 3 — Status: Partially blocked

**Interventions A and B are independent of the normalization finding and can be submitted as-is:**

| ID | Change | Valid? |
|----|--------|--------|
| A — `sdf_repro_clamp` | `sdf_clamp: 0.1` | ✅ Valid |
| B — `sdf_repro_noeikonal` | `use_eikonal: false` | ✅ Valid |
| C — `sdf_repro_boxnorm` | Switch sphere→box | ❌ Invalid — already box |

**Proposed redesign for Intervention C:**

The meaningful alternative normalization would be to switch **box → sphere**: scale the shape to fit within a unit sphere (`max_norm = 0.99`) instead of a unit cube. This would:
- Reduce max surface point norm from ~1.13 to 0.99
- The vol_points in `[-1,1]³` would then extend further beyond the shape (max SDF ≈ 1.73 - 0.99 × radius_factor), so alone this doesn't obviously help

A more targeted Intervention C given the actual findings would be:

**C′ — `sdf_repro_tightvol`**: Reduce the vol_point sampling range from `[-1,1]³` to `[-0.9,0.9]³` (matching the shape bounding box). This requires a preprocessing change but would reduce max SDF from 1.35 to ~0.4 and eliminate the "large SDF" concern entirely. This is a direct fix for the confirmed issue.

Alternatively, **C′ — `sdf_repro_eikramp`**: Ramp `lambda_eikonal` from 0.0 → 0.001 linearly over epochs 0–100, keeping everything else unchanged. This was the highest-priority recommendation from `loss_diagnosis.md` and doesn't require any preprocessing change.

**Awaiting your decision on what Intervention C should be before submitting any jobs.**

---

## (d–e) Phases 4–5

Not yet started. Phase 3 submissions blocked pending Intervention C decision.

---

## Summary

1. **670146/147/148 cancelled.** 670151 (pc_repro) running.
2. **Normalization is already box** — collaborator's description was inverted. Large SDF values (max 1.35) are confirmed but arise from the existing box setup, not a sphere/box mismatch.
3. **Intervention C is invalid as specified.** Proposed alternatives: `sdf_repro_tightvol` (reduce vol_points sampling range) or `sdf_repro_eikramp` (linear eikonal ramp).
4. **Interventions A and B are ready to submit** whenever you confirm the plan.
