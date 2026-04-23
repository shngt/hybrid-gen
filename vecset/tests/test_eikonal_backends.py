"""Eikonal double-backward test: SDPA-math vs FlashAttention vs SDPA-auto.

Each backend wraps an Attention-like block exercising the exact same code path
as engine_ae.points_gradient (autograd.grad(..., create_graph=True), then
loss.backward()).  We measure per-parameter gradient norms on attention layers
vs MLP layers to detect silent zeroing / NaN of second-order gradients.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def attn_math(q, k, v):
    # SDPA with explicit math backend (supports double-backward).
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v)


def attn_flash(q, k, v):
    # flash_attn_func expects [B, N, H, D]; inputs here are [B, H, N, D].
    from flash_attn import flash_attn_func
    q_ = q.transpose(1, 2).contiguous()
    k_ = k.transpose(1, 2).contiguous()
    v_ = v.transpose(1, 2).contiguous()
    out = flash_attn_func(q_, k_, v_)
    return out.transpose(1, 2).contiguous()


def attn_sdpa_auto(q, k, v):
    # SDPA with default backend priority (Flash → mem-efficient → math).
    return F.scaled_dot_product_attention(q, k, v)


class MiniSDF(nn.Module):
    def __init__(self, dim=128, heads=4, attn_fn=None):
        super().__init__()
        self.heads = heads
        self.point_embed = nn.Linear(3, dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, dim * 2, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.attn_fn = attn_fn

    def forward(self, coords, context):
        # coords: [B, N, 3], context: [B, M, dim]
        h = self.heads
        x = self.point_embed(coords)
        q = rearrange(self.to_q(x), 'b n (h d) -> b h n d', h=h)
        kv = self.to_kv(context)
        kv = rearrange(kv, 'b n (p h d) -> b n p h d', h=h, p=2)
        k, v = kv.unbind(dim=2)
        k = rearrange(k, 'b n h d -> b h n d')
        v = rearrange(v, 'b n h d -> b h n d')
        out = self.attn_fn(q, k, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.head(self.to_out(out)).squeeze(-1)  # [B, N]


def run_backend(name, attn_fn, dtype, seed=0):
    torch.manual_seed(seed)
    device = 'cuda'
    model = MiniSDF(dim=128, heads=4, attn_fn=attn_fn).to(device=device, dtype=dtype)
    coords = torch.randn(2, 64, 3, device=device, dtype=dtype, requires_grad=True)
    context = torch.randn(2, 32, 128, device=device, dtype=dtype)

    try:
        sdf = model(coords, context)
        grad = torch.autograd.grad(
            outputs=sdf, inputs=coords,
            grad_outputs=torch.ones_like(sdf),
            create_graph=True, retain_graph=True, only_inputs=True,
        )[0]
        eikonal = (grad.norm(2, dim=-1) - 1).pow(2).mean()
        eikonal.backward()
    except Exception as e:
        return {'name': name, 'status': f'EXCEPTION: {type(e).__name__}: {e}'}

    norms = {}
    for pname, p in model.named_parameters():
        g = p.grad
        if g is None:
            norms[pname] = 'None'
        elif torch.isnan(g).any():
            norms[pname] = 'NaN'
        elif torch.isinf(g).any():
            norms[pname] = 'Inf'
        else:
            norms[pname] = float(g.float().norm().item())
    return {'name': name, 'status': 'ok', 'norms': norms,
            'eikonal_loss': float(eikonal.item())}


def main():
    print(f'torch {torch.__version__}  cuda {torch.version.cuda}')
    try:
        import flash_attn
        print(f'flash_attn {flash_attn.__version__}')
    except ImportError:
        print('flash_attn NOT installed')

    backends = [
        ('sdpa_math_fp32', attn_math, torch.float32),
        ('sdpa_math_bf16', attn_math, torch.bfloat16),
        ('sdpa_auto_fp32', attn_sdpa_auto, torch.float32),
        ('sdpa_auto_bf16', attn_sdpa_auto, torch.bfloat16),
        ('flash_attn_bf16', attn_flash, torch.bfloat16),
    ]
    results = [run_backend(n, fn, dt) for (n, fn, dt) in backends]

    attn_params = ['to_q.weight', 'to_kv.weight', 'to_out.weight', 'to_out.bias']
    mlp_params = ['point_embed.weight', 'head.0.weight', 'head.2.weight']

    print('\n' + '=' * 78)
    print(f'{"backend":<22} {"status":<10} {"eik":<10} '
          f'{"to_q":<12} {"to_kv":<12} {"to_out":<12} {"head":<12}')
    print('=' * 78)
    for r in results:
        if r['status'] != 'ok':
            print(f'{r["name"]:<22} {r["status"]}')
            continue
        n = r['norms']
        def fmt(k):
            v = n.get(k, '?')
            return f'{v:.3e}' if isinstance(v, float) else str(v)
        print(f'{r["name"]:<22} {"ok":<10} {r["eikonal_loss"]:<10.3f} '
              f'{fmt("to_q.weight"):<12} {fmt("to_kv.weight"):<12} '
              f'{fmt("to_out.weight"):<12} {fmt("head.0.weight"):<12}')

    print('\nInterpretation:')
    print('  - If flash_attn raises / NaN / zeros attn grads but sdpa_math does not,')
    print('    eikonal does not regularize attention when flash_attn is used.')
    print('  - MLP grads (point_embed, head) should be non-zero in all cases.')


if __name__ == '__main__':
    main()
