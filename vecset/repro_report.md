# Repro Runs Report

**Runs:** `vecset_full_{sdf,sdf_ld32,both,pc}_repro`  
**Jobs:** 670146, 670147, 670148, 670151 (8 GPUs, 8 nodes, Apr 20 2026)  
**Status: ALL RUNS ARE PARTIAL** — jobs completed ~50–53 epochs out of 800 target before hitting SLURM wall time. Results below cover only the first ~6% of planned training.

---

## 1. Configuration Changes vs Earlier Runs

| Parameter | Earlier (663xxx, 4-GPU) | Repro (670xxx, 8-GPU) | Notes |
|-----------|------------------------|----------------------|-------|
| `epochs` | 300 | **800** | 2.7× longer target |
| `warmup_epochs` | 5 | **40** | 8× longer warmup |
| `blr` | 5.0e-05 | **1.0e-04** | 2× higher base LR |
| `actual lr` | 2.5e-05 | **5.0e-05** | Scales with GPU count |
| GPUs | 4 | **8** | 2× more compute |
| arch (sdf, ld32) | `point_vec1024x16_dim1024_depth24_nb_patch_pc` | **`point_vec1024x16_dim1024_depth24_nb`** | `_patch_pc` encoder removed for SDF-only runs |
| arch (both, pc) | `point_vec1024x16_dim1024_depth24_nb_patch_pc` | `point_vec1024x16_dim1024_depth24_nb_patch_pc` | Unchanged |
| `sdf_clamp` | `null` | **`null`** | **NOT changed — SDF clamping still disabled** |
| `lambda_eikonal` | 0.001 | 0.001 | Unchanged |
| `use_eikonal` (pc run) | true | **false** | PC run now correctly disables eikonal |

**Key changes in plain terms:** longer training target, much longer warmup, higher learning rate, more GPUs, and a different encoder architecture for the SDF-only runs. The core eikonal configuration is unchanged.

---

## 2. SDF Clamping Status

**`sdf_clamp: null` in all four repro runs.** SDF clamping is not active.

This was flagged as a recommended fix in the loss diagnosis — unbounded SDF gradients near sharp geometry are a contributing trigger for eikonal explosions. All repro runs were submitted without this change.

---

## 3. Loss Curves (Epochs 0–52, Partial)

### vecset_full_sdf_repro — SDF only, x16 arch (`_nb`)

```
Ep   loss    vol     eikonal   Notes
───────────────────────────────────────────────────────
  0  0.419  0.235   0.98      Start (same as initialization)
  4  0.386  0.197   0.64      Warming up
  8  0.268  0.084   0.82      Best vol so far
 13  0.256  0.078   0.93      Best point (vol=0.078)
 18  0.253  0.076   0.87      Still learning
 19  0.333  0.138   1.35      ⚠ Regression begins
 20  0.432  0.235   1.01      ⚡ RESET — vol back to initialization
21–52  0.419–0.424  0.235  0.77–1.0   Stuck at initialization
```

**Collapsed at epoch 20.** This is the same catastrophic eikonal-induced reset seen in the earlier runs, happening earlier. The warmup hasn't prevented it — see §4 for why.

### vecset_full_sdf_ld32_repro — SDF only, x32 arch (`_nb`)

```
Ep   loss    vol     eikonal   Notes
───────────────────────────────────────────────────────
  0  0.419  0.235   0.99
  6  0.318  0.122   0.88      Warming up
 11  0.252  0.077   0.75      Best point (vol=0.077)
 14  0.249  0.074   0.77      Best point overall
 19  0.316  0.112   1.21      ⚠ Regression
 21  0.417  0.213   1.18      ↓
 22  0.432  0.235   1.00      ⚡ RESET
23–53  0.419–0.439  0.235  0.43–1.04  Stuck at initialization
```

Same pattern. Reaches vol≈0.074 before collapsing at epoch 22.

### vecset_full_both_repro — SDF + PC Chamfer, x16 arch (`_nb_patch_pc`)

```
Ep   loss    vol     eikonal  chamfer  Notes
────────────────────────────────────────────────────────────────
  0  1.132  0.235   0.99     0.713
  8  0.420  0.102   0.75     0.118    Rapid initial descent
 12  0.373  0.074   0.74     0.119    Best vol (0.074)
 13  0.367  0.073   0.76     0.115    Best point overall
22–29  0.38–0.48  0.073–0.102  0.78–1.43  0.13–0.19  Oscillating
 30  0.700  0.170   3.53     0.325    ⚠ Eikonal spike
 34  0.938  0.231   18.61    0.499    ⚡ Worst spike — eikonal=18.6
35–49  0.63–0.88  0.23–0.23  0.9–3.2  0.25–0.49  vol back to initialization
```

The both_repro run is **worse than the old both run** for the same epoch range. The old both-run's vol stayed at 0.06–0.10 throughout 222 epochs; here vol resets to 0.23 by epoch 34. The higher LR (2× blr) is overcoming the stabilizing effect of the Chamfer term.

### vecset_full_pc_repro — PC Chamfer only, `use_eikonal=false`

```
Ep   loss     chamfer  Notes
─────────────────────────────────────────
  0  0.714    0.178
  1  0.310    0.077    Rapid drop
  2  0.159    0.040
  8  0.095    0.024    Converging well
 19  0.066    0.016
 28  0.062    0.016
 47  0.060    0.015    Still slowly improving, no instability
```

**Perfectly clean convergence, no instability at all.** The PC-only run with `use_eikonal=false` is the only repro run that is not stuck. Chamfer at epoch 47 (0.015) is already far better than the old PC run's final state — this run is on track.

---

## 4. Why the Longer Warmup Didn't Help

The 40-epoch warmup was intended to stabilize early training. But the repro also doubled the base LR (`blr: 1e-4` vs `5e-5`). The actual LR at any given epoch during warmup is:

```
lr(t) = blr × (actual_lr_scale) × (t / warmup_epochs)
```

At epoch 20 (halfway through warmup), the repro's LR is already `≈ 2.5e-5` — the same as the old run's **peak** LR. So the model hits the same absolute LR threshold at epoch 20 regardless of whether warmup is 5 or 40 epochs. The LR ramp is twice as steep (because blr doubled), neutralizing the benefit of the longer warmup window.

| Run | LR at collapse | Epoch of collapse |
|-----|---------------|-----------------|
| Old sdf (663092) | 2.5e-5 (peak) | ~15–20 |
| Repro sdf (670146) | ~2.5e-5 (mid-warmup) | 19–20 |

The collapse LR threshold is approximately **2.5e-5** in both cases. The warmup change had no effect.

---

## 5. Summary Table

| Run | Epochs done | Best vol | Stable? | Same issue as old? |
|-----|------------|----------|---------|-------------------|
| `sdf_repro` | 52 / 800 | 0.076 (ep13) | ✗ Collapsed ep20 | Yes — identical reset |
| `sdf_ld32_repro` | 53 / 800 | 0.074 (ep14) | ✗ Collapsed ep22 | Yes — identical reset |
| `both_repro` | 49 / 800 | 0.073 (ep13) | ✗ Collapsed ep34 | **Worse** than old both run |
| `pc_repro` | 46 / 800 | 0.015 chamfer | ✓ Converging | N/A — no eikonal |

The pc_repro is the only run making genuine progress. All SDF-involved runs collapsed within 20–34 epochs, before the 40-epoch warmup even completed.

---

## 6. What Needs to Change Before Resubmitting

The repro runs made three changes (longer warmup, higher LR, more GPUs) and left the eikonal configuration untouched. The results confirm the conclusion from the loss diagnosis: **the problem is the eikonal training dynamics, not the LR schedule or GPU count.**

Recommended changes for the next submission (see `loss_diagnosis.md` §4 for details):

1. **`sdf_clamp: 0.1`** — currently null in all runs; this is the most direct fix for unbounded SDF gradients
2. **Ramp `lambda_eikonal` from 0 to 0.001 over epochs 0–100** — let SDF values converge before enforcing the eikonal constraint
3. **Reduce `blr` back to `5e-5`** (or keep `1e-4` but reduce `lambda_eikonal` proportionally) — the 2× LR increase is making the both_repro collapse despite the Chamfer stabilizer
4. The longer warmup (40 epochs) and 800-epoch target are good ideas — keep them once the instability is fixed
