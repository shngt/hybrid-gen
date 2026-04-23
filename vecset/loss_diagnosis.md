# SDF Run Loss Curve Diagnosis

**Runs:** `vecset_full_sdf` (x16 arch, epochs 0–184) and `vecset_full_sdf_ld32` (x32 arch, epochs 0–206)  
**Reference:** `vecset_full_both` (x16 + Chamfer, epochs 0–222) included as control

---

## 1. What the Loss Curves Actually Show

### vecset_full_sdf (x16, SDF-only)

```
Phase        Epochs     loss      vol       eikonal   Notes
─────────────────────────────────────────────────────────────────
Init descent  0–14      0.42→0.24  0.235→0.073  0.9→1.2   Normal learning
Regression    15–37     0.26→0.36  0.08→0.15    1.2→2.8   Eikonal creeping up
RESET #1      38–64     0.41→0.42  0.22→0.235   1.0–1.9→0.9997  Catastrophic
Spike+reset   66–67     0.47       0.21         15.3, 12.8
Plateau       68–89     0.42       0.23         1.0–2.8   Stuck at init
Spike         90–91     0.40/0.39  0.20/0.19    6.1, 7.0  Brief recovery
Spike         105–107   0.43/0.75/0.60  0.21/0.20  14.8/175/84.5  WORST SPIKE
RESET #2      108–146   0.42       0.235        ~1.0      Back to init exactly
Brief recov.  147–152   0.34→0.32  0.15→0.13    2.0→1.8
RESET #3      154–end   0.41       0.23         1.1–3.0   Stuck again
Final state   184        0.4183     0.2346        1.3       Same as epoch 0
```

**The loss at epoch 184 is identical to epoch 0.** Net progress: zero.

### vecset_full_sdf_ld32 (x32, SDF-only)

Same pattern but less catastrophic — never fully resets to initialization, oscillates in a higher band:

```
Phase        Epochs     loss      vol       eikonal
─────────────────────────────────────────────────────
Init descent  0–5       0.42→0.26  0.235→0.079  0.9→0.8  Better than x16
Regression    6–46      0.28→0.41  0.09→0.23    1.0→3.5
RESET #1      47–82     0.41→0.42  0.22→0.235   1.5–5.0→0.7–0.9
Stuck         82–127    0.42       0.23         0.7–1.4
Oscillation  128–206    0.35–0.42  0.16–0.23    2–8      Never converges
Final state   206        0.3624     0.1670        3.6      Marginal improvement
```

The x32 arch is somewhat more resilient but still stuck. It occasionally dips to loss≈0.35 but never sustains it.

### vecset_full_both (x16, SDF+Chamfer) — control

```
Phase        Epochs     loss      vol       eikonal   chamfer
─────────────────────────────────────────────────────────────────────────
Init descent  0–17      0.94→0.33  0.235→0.059  0.98→0.82   0.52→0.10
Oscillation  18–end     0.33–0.59  0.06–0.16    0.8–4.5     0.10–0.24
Final state   222        0.4334     0.0942        1.44        0.1572
```

**Critical observation**: In the both-run, vol_loss NEVER resets to 0.235. It stays in the range 0.06–0.16 throughout. The Chamfer term is preventing the collapse that destroys the SDF-only runs.

---

## 2. Root Cause: Eikonal-Induced Catastrophic Resets

The pattern is unambiguous. Every catastrophic reset in `vecset_full_sdf` is caused by the eikonal loss exploding, which then drives the network weights toward a degenerate fixed point.

### The degenerate attractor

When the eikonal loss spikes (e.g., to 175 at epoch 106), the optimizer receives a massive gradient signal to satisfy `||∇f|| = 1` everywhere. This gradient overwhelms the SDF reconstruction signal and pushes the weights toward a state where:
- Eikonal ≈ 1.0 (all SDF gradients have unit norm) ✓
- vol_loss ≈ 0.235 (SDF values are random/uninformative) ✗

This is a **legitimate local minimum of the eikonal-dominated loss**: a network that outputs a smooth, unit-gradient field but doesn't encode the actual shape. After settling here, the loss reads exactly 0.419 ± 0.001 — the same as random initialization — and stays there for tens of epochs.

The "stuck at eikonal=0.9997" signature (not 0.9999 or 1.0001, but precisely 0.9997 for runs of 10+ epochs) confirms the network has found this fixed point and the optimizer is barely moving.

### Why the both-run avoids this

The Chamfer PC loss forces `vol_loss` to stay meaningful (vol stays ≤0.16). Even when eikonal spikes, the Chamfer gradient says "these network weights can still reconstruct a point cloud" — preventing full collapse. The SDF head can't go all the way to random values without also destroying the shared latent representation used by the PC head.

### Why x32 is slightly better

More patch dimensions (`x32` vs `x16`) in the encoder give the latent more capacity to encode geometry. This doesn't prevent instability but slightly shifts the balance so the recovery phases (loss 0.35) are more persistent.

---

## 3. Why Eikonal Spikes in the First Place

Looking at *when* spikes start: in `vecset_full_sdf`, the first sustained regression begins around **epoch 15** (eikonal goes from 1.0→1.7→2.8 over epochs 7→16→21). This correlates with the warmup ending at epoch 5 (LR reaches max ~2.5e-5). Once at peak LR, gradient updates are large enough to occasionally push the SDF into high-curvature regions (near sharp edges), which need large spatial gradients → eikonal violation → instability cascades.

Confirming factors:
- `sdf_clamp: null` — SDF values are unbounded, so the network can produce arbitrarily large gradients near sharp features
- `lambda_eikonal: 0.001` — small enough that eikonal is usually ignored, but when it spikes to 175, it contributes 0.175 to total loss (comparable to near_loss × lambda=10 × 0.035 = 0.35)
- `warmup_epochs: 5` — very short warmup (1.7% of training), LR is aggressive for most of training
- No eikonal scheduling — penalty is constant from epoch 0 to 300

---

## 4. Recommended Fixes (in priority order)

### Fix 1: Ramp eikonal weight from zero (highest priority)

Let the network learn SDF values first, then gradually enforce the eikonal constraint:

```yaml
decoder:
  use_eikonal: true
  lambda_eikonal: 0.0001       # Start very small (was 0.001)
  # Add in engine_ae.py: lambda_eikonal = min(0.001, 0.0001 + epoch * 0.00001)
```

Or implement a linear ramp from 0 to 0.001 over epochs 0–100. The `vecset_full_sdf` run shows the network CAN reach vol≈0.073 if eikonal pressure is low (first 14 epochs). The ramp gives it time to establish before eikonal kicks in.

### Fix 2: Add SDF clamping

```yaml
decoder:
  sdf_clamp: 0.1    # Clamp SDF values to [-0.1, 0.1]
```

This prevents unbounded SDF gradients near sharp features, which is the immediate trigger for eikonal spikes. Widely used in DeepSDF and follow-on work.

### Fix 3: Longer warmup

```yaml
train:
  warmup_epochs: 20   # was 5
```

The instability starts immediately after warmup ends (epoch 5 → spike at epoch 7). More warmup gives the network time to establish stable SDF geometry at low LR before the full learning rate is applied.

### Fix 4: Per-term gradient clipping on eikonal

In `engine_ae.py`, compute the eikonal gradient separately and clip it before combining with the SDF reconstruction gradients. This prevents a single eikonal spike from corrupting the entire parameter update.

### Fix 5: Reduce base LR

```yaml
optimizer:
  blr: 2.0e-05    # was 5.0e-05
```

The both-run uses blr=5e-05 and also oscillates, but less catastrophically. A lower LR trades convergence speed for stability.

---

## 5. Quick Diagnostic Summary

| Run | Best vol achieved | Sustained? | Root cause |
|-----|-----------------|-----------|-----------|
| `vecset_full_sdf` | 0.073 (ep12) | No — resets to 0.235 | Eikonal explosion → degenerate attractor |
| `vecset_full_sdf_ld32` | ~0.079 (ep4) | No — oscillates 0.16–0.23 | Same, less severe |
| `vecset_full_both` | 0.059 (ep17) | Partial — stays 0.06–0.16 | Chamfer prevents full collapse |

The SDF reconstruction (vol_loss) IS working in the first ~15 epochs. The architecture is sound. The problem is purely the training dynamics: eikonal regularization is destabilizing an otherwise learning network.
