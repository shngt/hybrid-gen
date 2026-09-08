# Split CSVs (carried explicitly — normally gitignored + live in the data dir)

Format: `synset,model_id,synset` (eval scripts read column 1 = `model_id`).

## sp53252 / reimpl split — there is NO split file upstream
sp53252's dataset defines the split **procedurally** (`crossdecode_reimpl/utils/objaverse.py`,
mirrored in `eval.py`): sort all npz by path, take the **last 10% as val, first 90% as train**:
```python
all_files = sorted(glob.glob(os.path.join(dataset_folder, '**', '*.npz'), recursive=True))
n_val = max(1, int(0.1 * len(all_files)))
train, val = all_files[:-n_val], all_files[-n_val:]
```
For `shapenet_sph_pts_npz` (50110 files) → train 45099 / val 5011. This is **regenerable from the data
alone** on any machine (deterministic sorted-glob) — no file needed.

- `shapenet_train_reimplsplit.csv` (45099) / `shapenet_val_reimplsplit.csv` (5011) — that split written
  out explicitly, so our eval tooling can consume it without re-globbing.

## Decontaminated eval split (NOT regenerable — carry this one)
- `shapenet_val_common_clean.csv` (477) — reimpl-val ∩ our-val, with train/val contamination removed.
  This is the split all the consistency + OOD comparisons use. Default `--csv` for
  `crossdecode_reimpl/{consistency_reimpl,recon_gt_reimpl}.py`. Built from an intersection, so it can't
  be reproduced from one dataset — it must travel.

## Our watertight default split
- `shapenet_train.csv` / `shapenet_val.csv` — default split over our `shapenet_npz_spher` (watertight).

## Regenerate the reimpl split (if ever needed)
```python
import glob, os
f = sorted(glob.glob('<data>/**/*.npz', recursive=True))
n = max(1, int(0.1*len(f)))
train, val = f[:-n], f[-n:]
```
