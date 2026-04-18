# VecSetX publication plan — exact action list

## Context

**Core claim (user-stated):** Orthogonal decoders with different inductive biases (SDF, PC, Occ) create an enriched shared latent space that improves reconstruction *and* generation quality across representations. Consistency losses demonstrate how representations can help each other.

**Scope:** Multi-category ShapeNet, conference paper. Budget: >3 GPU-weeks.

## What already exists (audited)

### AE runs completed to epoch ≥999 (chairs `03001627` only)

**Single-decoder baselines:**
- `exp_sdf_only_1k` — SDF-only, has `eval_mesh_r256_val.json`. ✓
- `exp_pc_only_1k` — PC-only, has `eval_pc_val.json`. ✓
- `chairs_occ_only_dcgan` — Occ-only, **NO eval files**. ✗

**Joint {SDF, PC} (17 configs):** `chairs_both` (no ckpt), `exp_both_nosurfel_1k`, `exp_surfel_cons500_1k`, `exp_surfel_consramp_1k`, + `pointnet_both_surfel*` variants — all with full evals.

**Joint {SDF, PC, Occ} with DCGAN (21 configs):** main ablation table in CLAUDE.md. Most have `eval_mesh_r256_val.json` + `eval_pc_val.json`. **Only the `_dcgan` and `_dcgan_cons500` and `_cons500_wt0.5` have `eval_occ_r64_val.json`.** Missing occ eval: 6 of the occ-cons variants (`occcons500_wt{0.1,1.0}`, `occmargin500_wt1.0`, `occmargindetach500_wt1.0`, `occcons100to500_...`, `cons500_xonly`, `cons500_wt0.5_xonly`).

**Pairs {SDF,Occ} and {PC,Occ}:** configs exist (`pointnet_sdf_occ_surfel.yaml`, `pointnet_pc_occ_surfel.yaml`) but **NO run completed for either**. ✗

**Dead-zone variants:** 3 configs (`occdeadzone{500,100,100_nomargin}_wt1.0`), all aborted before any checkpoint saved. ✗

### Flow runs completed to ep ≥999 (21 dirs)

Have `eval_gen_metrics.json` (4 of 21): `crosscons_ramp`, `sdf_1k`, `surfel_1k`, `unified_ep999`.

No generation metrics (17 of 21): `chairs_both_dcgan`, `chairs_both_dcgan_cons500_wt0.5`, `_xonly`, `chairs_both_film`, `exp_both_nosurfel_1k`, `exp_surfel_cons500_1k`, `exp_surfel_consramp_1k`, `pc_1k`, `pointnet_both*` (5 variants), `pointnet_sdf*` (2 variants).

### Latent caches (`output/latents/`)

Caches exist for 20 AEs, including single-decoder: `exp_sdf_only_1k`, `exp_pc_only_1k`. **No latent cache for `chairs_occ_only_dcgan`.**

### What the project lacks

- **Multi-category data:** only `03001627/` preprocessed in `../data/shapenet_npz/`. Splits in `shapenet_{train,val}.csv` are chairs-only.
- **Multi-seed:** zero.
- **VecSet transformer runs:** `vecset_both_xattn_pc_2k` stopped at ep 820; patch-decoder configs never run.
- **Joint {SDF,Occ} and {PC,Occ}:** never trained — blocks a clean orthogonal-decoder pairwise ablation.

## Exact action list

Steps are numbered so we can track them independently. Priorities: **P0** = unblocks writing; **P1** = needed for main claim; **P2** = strengthens claim; **P3** = nice-to-have.

### P0 — Close eval gaps on existing models (no new training, minutes–hours each)

**E1.** Run occ eval + mesh eval + (if possible) pc eval on `chairs_occ_only_dcgan` (ep 999). Outputs: `eval_occ_r64_val.json`, `eval_mesh_r256_val.json` (occ→MC). *Reason: Occ-only baseline is currently unmeasured.*

**E2.** Run occ eval (`eval/evaluate_occ.py`) on the six SDF+PC+Occ runs missing it: `chairs_both_dcgan_cons500_{occcons500_wt0.1, occcons500_wt1.0, occmargin500_wt1.0, occmargindetach500_wt1.0, occcons100to500_then_cons500_wt1.0, cons500_xonly, cons500_wt0.5_xonly}`. *Reason: to show whether the cons variants improve the Occ representation — central to the "improves across representations" claim.*

**E3.** Run consistency eval (`eval/eval_consistency.py`) on the full headline set so each model gets an encode-consistency + flow-consistency number. Current coverage is sparse.

**E4.** Run generation eval (`sample_flow.py` + `eval/eval_generation.py`) on the 17 completed flow runs missing `eval_gen_metrics.json`. *Reason: this is the primary quantitative evidence for "enriched latent → better generation".*

### P1 — Fill the orthogonal-decoder pair ablation (2 new AE runs, ~2 GPU-days)

**A1.** Train `pointnet_sdf_occ_surfel.yaml` ({SDF, Occ}) to ep 999, then eval mesh + occ. *Reason: currently unmeasured pair. Directly supports orthogonal-decoder claim.*

**A2.** Train `pointnet_pc_occ_surfel.yaml` ({PC, Occ}) to ep 999, then eval pc + occ. *Reason: same.*

Review both config files first — they predate some recent arch changes, may need updating to match the `chairs_both_dcgan` recipe (DCGAN occ decoder, normals, etc.) so the pair comparison is apples-to-apples with the triplet.

### P1 — Multi-category extension (data prep + 10 AE runs + 10 flow runs)

**D1.** Data preprocessing for 2 additional categories (recommended: `02691156` airplane + `02958343` car — standard choices with largest counts after chairs). Need:
- The preprocessing pipeline that produced `03001627/*.npz` (locate it; if not in repo, may be in a sibling directory).
- Regenerate `shapenet_{train,val}.csv` with a category column so splits can be filtered. Check `utils/shapenet.py` for whether it already supports a category filter in memory (if not, small dataloader change).

**D2.** Once data exists, train 5 headline configs × 2 new categories = **10 AE runs**:
- SDF-only (clone `exp_sdf_only_1k`)
- PC-only (clone `exp_pc_only_1k`)
- Occ-only (clone `chairs_occ_only_dcgan`)
- Joint no-cons (clone `chairs_both_dcgan`)
- Joint + best cons — variant TBD from Phase-A consolidation (likely `chairs_both_dcgan_cons500`, i.e. cross-cons λ=1.0 at ep 500)

**D3.** Cache latents + train flow + eval generation for the same 10 runs.

### P1 — Headline chairs table and figures (no new runs; analysis only)

**T1.** Build `output/ae/analysis/master_table.csv`: rows = {decoder set × consistency variant}, cols = SDF CD (×10³), PC CD (×10³), Occ IoU, Gen-MMD, Gen-COV, Gen-1NNA. Use existing eval JSONs + ones produced by E1-E4.

**T2.** Headline decoder-set comparison figure: bars showing per-representation quality for {SDF}, {PC}, {Occ}, {SDF,PC}, {SDF,Occ}, {PC,Occ}, {SDF,PC,Occ}. Uses runs from E1–E4 + A1–A2.

**T3.** Latent-richness analysis (currently missing):
- Linear probe on held-out val latents for surface-area / volume / aspect ratio (simple shape features), comparing single-decoder vs triplet latents.
- t-SNE of val latents colored by coarse class (if multi-category data arrives in time).

### P2 — Hyperparameter sensitivity (4–6 new chairs runs, ~1 GPU-week)

Only pursue after T1 confirms the cons variant matters. Candidate sweeps (pick one, not all):

**H1.** Cross-cons weight: we have 0.5 and 1.0; add 0.25 and 2.0 → 2 new runs.

**H2.** Cross-cons start epoch: we have 500 and 100→500-schedule; add 0 and 250 → 2 new runs.

**H3.** SDF-Occ cons variant (including finishing dead-zone): `occdeadzone500_wt1.0` (with `margin_mult=2.0`) and `occdeadzone100_wt1.0` → 2 new runs. *Only if SDF-Occ cons is found to matter in T1; otherwise demote to a footnote.*

### P2 — Multi-seed variance on headline numbers (6 new AE + 6 flow runs, ~1 GPU-week)

**S1.** Re-run 2 seeds (seeds 1, 2 in addition to existing seed 0) for: `chairs_both_dcgan`, `chairs_both_dcgan_cons500`, `exp_sdf_only_1k`, `exp_pc_only_1k`, `chairs_occ_only_dcgan`, and `A1` or `A2` (whichever pair looks best). Confirm `train.py` supports `--seed` override; `base.yaml` exposes it.

### P3 — Architecture-agnosticism (1–4 new AE runs, ~1–4 GPU-days)

**V1.** Resume `vecset_both_xattn_pc_2k` from ep 820 → 1000; eval.

**V2.** Optional: pick the most informative decoder set (likely triplet) and run it with VecSet patch decoders (`vecset_patch_both.yaml`) for an arch-invariance row in the headline table.

## Prioritized next steps

1. **Today/this week (P0):** E1–E4. All compute-cheap; unblocks the master table and generation figure.
2. **Next (P1 AE):** A1 + A2 (pair runs) — 2 GPU-days.
3. **Parallel (P1 data):** D1 data prep — engineering, not compute.
4. **Week 2–3 (P1 multi-cat):** D2 + D3 — biggest chunk.
5. **Week 3–4 (P1 writing):** T1–T3 as results arrive.
6. **Week 4+ (P2):** H* and S* if compute remains; otherwise cut.
7. **Opportunistic (P3):** V1 during idle GPUs.

## Critical files to be modified / added

- Eval commands: reuse `vecset/eval/{evaluate_mesh.py, evaluate_occ.py, eval_consistency.py, eval_generation.py}` — no changes expected.
- `vecset/cache_latents.py` + `vecset/train_flow.py` — needed for the `chairs_occ_only_dcgan` flow pipeline (E4 will reveal if this runs cleanly for an Occ-only AE with no PC/SDF decoder).
- `vecset/configs/pointnet_sdf_occ_surfel.yaml`, `pointnet_pc_occ_surfel.yaml` — review + update to match `chairs_both_dcgan` recipe if out-of-date (A1, A2).
- `vecset/utils/shapenet.py` — add category filter in CSV parsing (D1) if not already supported.
- `../data/shapenet_npz/` — new category subdirs + updated split CSVs (D1).
- New: `vecset/eval/latent_analysis.py` — linear probe + t-SNE (T3).
- `vecset/output/ae/analysis/master_table.csv` — headline table (T1).

## Verification

- After P0: master table has ≥30 rows populated end-to-end (SDF CD, PC CD, Occ IoU, Gen metrics). Flow generation metrics exist for ≥15 runs.
- After A1/A2: {SDF,Occ} and {PC,Occ} eval JSONs in their output dirs.
- After D1: `../data/shapenet_npz/02691156/` and `/02958343/` exist with `.npz` files; `shapenet_train.csv` has category column; a chairs-only filter reproduces the current chairs numbers.
- After D2/D3: 10 new AE dirs + 10 new flow dirs with eval JSONs.
- After T3: `latent_analysis.py` produces linear-probe table (held-out R²) and t-SNE figure.

## Open questions to resolve before executing

1. Which cons variant becomes the "joint + best cons" in D2? Resolve via T1.
2. Are the `pointnet_sdf_occ_surfel.yaml` / `pointnet_pc_occ_surfel.yaml` configs already using the DCGAN occ decoder + surfel input? Need a quick diff-against `chairs_both_dcgan.yaml` before launching.
3. Does the preprocessing pipeline for new categories live in this repo or elsewhere? If elsewhere, budget extra time.
