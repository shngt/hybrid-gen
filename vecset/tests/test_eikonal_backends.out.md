# Eikonal double-backward: SDPA-math vs FlashAttention vs SDPA-auto

**Run:** c621-151 (GH200), torch 2.6.0+cu126, flash_attn 2.8.4, bf16 inputs

## Results (parameter grad norms after `eikonal.backward()`)

| backend             | status     | eik   | to_q       | to_kv      | to_out     | head.0     |
|---------------------|------------|-------|------------|------------|------------|------------|
| sdpa_math_fp32      | ok         | 0.995 | 2.70e-02   | 4.18e-02   | 3.27e-02   | 4.11e-02   |
| sdpa_math_bf16      | ok         | 0.992 | 2.70e-02   | 4.17e-02   | 3.26e-02   | 4.11e-02   |
| sdpa_auto_fp32      | **RuntimeError** | — | — | — | — | — |
| sdpa_auto_bf16      | **RuntimeError** | — | — | — | — | — |
| flash_attn_bf16     | ok         | 0.992 | 2.70e-02   | **None**   | **None**   | **None**   |

## Exceptions

- `sdpa_auto_fp32` → `RuntimeError: derivative for aten::_scaled_dot_product_efficient_attention_backward is not implemented`
- `sdpa_auto_bf16` → `RuntimeError: derivative for aten::_scaled_dot_product_flash_attention_backward is not implemented`

## Interpretation

1. **PyTorch SDPA backends**: Flash and mem-efficient SDPA explicitly do NOT
   implement a double-backward rule. PyTorch raises a clear error. The math
   backend works.
2. **flash_attn 2.8.4**: Silently succeeds but only gradients to parameters
   **upstream of attention in the coords path** get populated:
   - `to_q`, `point_embed` (upstream of attention on the q-path): non-zero.
   - `to_kv`, `to_out`, `head` (downstream of attention, or through k/v): `None`.
3. flash_attn's custom autograd.Function returns the first-order grads as
   "leaves" w.r.t. second-order autograd. The second-order graph cannot cross
   the attention backward, so all params reachable only through that path get
   no gradient from `eikonal.backward()`.

## Consequence for Biao's original VecSetX (flash_attn)

Eikonal regularizes only the first linear layers on the query path. All
self-attention blocks, k/v projections, FFNs, and the output head receive
**zero eikonal gradient**. The loss is logged and seems to decrease, but
attention parameters never see the |∇f|=1 constraint.

## Consequence for our port (SDPA-math)

Eikonal correctly regularizes every parameter via full second-order backprop.
This is strictly *more* regularization than Biao's version, and is the likely
mechanism that drives ours into the degenerate fixed point (vol_loss resets
to initialization level) while his trains stably.
