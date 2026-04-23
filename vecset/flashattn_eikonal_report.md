# FlashAttention / eikonal double-backward investigation

**Author:** Shashank Gupta
**Date:** 2026-04-21

## Hypothesis

Biao's original VecSetX uses `flash-attn` (Tri Dao) for attention. Our port
replaced this with `F.scaled_dot_product_attention` and — after discovering
that the Flash/mem-efficient SDPA backends do not implement higher-order
gradients — forced the math backend (`models/utils.py:77`).

The math backend gives **correct** eikonal double-backward through *every*
attention parameter. flash_attn gives a **silently broken** double-backward
that zeroes the eikonal contribution to most attention parameters. Therefore
Biao's eikonal regularization is much weaker in practice than ours — plausibly
the reason our SDF training collapses into the degenerate |∇f|=1 fixed point
while his trains stably.

## Phase 1 — FlashAttention version / double-backward support

- Biao's README (`README.md:21`) installs **`flash-attn` (Tri Dao)**, the
  upstream CUDA implementation, not a wrapper.
- Installed version in our env: **flash_attn 2.8.4** (aarch64 build for GH200).
- PyTorch SDPA in torch 2.6: the Flash and memory-efficient backends have
  **no double-backward rule** (confirmed empirically, not just from docs).

## Phase 2 — Empirical gradient-flow test (`tests/test_eikonal_backends.py`)

Minimal `MiniSDF` with a single cross-attention block. Compute
`∂sdf/∂coords` via `autograd.grad(..., create_graph=True)`, then
`eikonal.backward()`. Measure grad norms on attention params vs MLP params.

| backend             | status             | eik   | to_q      | to_kv     | to_out    | head.0    |
|---------------------|--------------------|-------|-----------|-----------|-----------|-----------|
| sdpa_math_fp32      | ok                 | 0.995 | 2.70e-02  | 4.18e-02  | 3.27e-02  | 4.11e-02  |
| sdpa_math_bf16      | ok                 | 0.992 | 2.70e-02  | 4.17e-02  | 3.26e-02  | 4.11e-02  |
| sdpa_auto_fp32      | RuntimeError       | —     | —         | —         | —         | —         |
| sdpa_auto_bf16      | RuntimeError       | —     | —         | —         | —         | —         |
| **flash_attn_bf16** | **ok (silent)**    | 0.992 | 2.70e-02  | **None**  | **None**  | **None**  |

Exceptions under `sdpa_auto`:
- fp32 → `derivative for aten::_scaled_dot_product_efficient_attention_backward is not implemented`
- bf16 → `derivative for aten::_scaled_dot_product_flash_attention_backward is not implemented`

### Key observation

flash_attn **runs without error** but only populates gradients for
parameters *upstream* of attention on the query path (`to_q`,
`point_embed`). Everything *downstream* of attention or on the k/v path
(`to_kv`, `to_out`, the MLP head) gets `.grad == None`.

PyTorch's second-order autograd cannot cross flash_attn's custom backward —
it's effectively a leaf for `create_graph=True`. The eikonal loss reduces to
a regularizer on only the earliest layer of the decoder's cross-attention
block. All self-attention layers, FFNs, and the SDF output head receive zero
eikonal gradient.

## Phase 3 — Diagnostic training run (`vecset_full_sdf_ld32_flashattn`)

- Config: identical to `vecset_full_sdf_ld32_repro` (warmup=40, wd=0.01,
  blr=1e-4, eikonal=0.001) except the attention backend is `flash_attn`.
- Switched via env var `VECSET_ATTN_BACKEND=flash_attn` (new, default
  `sdpa_math`, so the rest of the codebase is unaffected).
- Node c621-151 (GH200), 1 GPU, accum_iter=32 → eff_batch=256.

**Expected if theory is correct:** vol_loss decreases smoothly; no reset to
initialization level (~0.235); eikonal loss can remain high and still not
destabilize training.

**Expected if theory is wrong:** same collapse as sdf_ld32_repro.

_(Phase 3 results will be added once training reaches epoch 50.)_

## Cross-signal — concurrent runs

| run               | change vs repro            | status                 |
|-------------------|----------------------------|------------------------|
| wd05              | wd 0.01 → 0.05             | killed → replaced by flashattn |
| warmup5           | warmup 40 → 5              | SLURM 674800 — scancelled |
| blr5e5            | blr 1e-4 → 5e-5            | killed → replaced by noeik |
| **flashattn**     | attention backend flash_attn | **running** on c621-151 |
| **noeik**         | `use_eikonal: false`       | **running** on c613-071 |

`noeik` is a stronger positive control: if eikonal itself is the destabilizer,
disabling it should clearly prevent collapse. If flashattn *also* stabilizes,
both point to the eikonal double-backward being the root cause (flashattn =
"eikonal regularizes only the first linear layer"; noeik = "eikonal is off
everywhere"). Both being stable is the expected theory-consistent outcome.

## Phase 4 — Recommendation

_(To be finalized after Phase 3 epoch 50.)_

Possible outcomes:
- **flashattn trains stably, others collapse** → fix option 1 (drop the
  math-backend override and use flash_attn), or fix option 2 (reduce
  `lambda_eikonal` until the SDPA-math setup matches flash_attn's effective
  regularization strength). Option 2 is preferable because it keeps
  mathematically correct gradients.
- **flashattn still collapses** → eikonal double-backward is not the root
  cause; look elsewhere (numeric precision, bf16 overflow, attention
  stability).
- **flashattn stable, blr5e5 also stable** → both help; joint test needed to
  separate.
