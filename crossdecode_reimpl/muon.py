"""Muon optimizer (orthogonalized-momentum) for the 2D hidden weight matrices, with AdamW for
everything else (embeddings, norms, biases, scalars) — a single optimizer object exposing one
`.step()` and per-group `lr`, so the existing lr_sched.adjust_learning_rate / loss_scaler path is
unchanged. Gate it with --optimizer muon; default stays plain AdamW.

DDP-safe: DDP all-reduces (averages) gradients before the optimizer step, so every rank sees the
same grad and computes the identical Newton-Schulz update on its replica — ranks stay in sync
(the NS compute is just redundant across ranks). No distributed sharding needed.

Muon ref: Keller Jordan et al. (modded-nanogpt). The orthogonalized update has ~unit scale, so Muon
LRs are usually LARGER than Adam's; here the LRs are passed explicitly by the caller.
"""
import torch


def zeropower_via_newtonschulz5(G, steps):
    """Quintic Newton-Schulz iteration -> approx orthogonalization of G (bf16, one matrix)."""
    assert G.ndim >= 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transpose = G.size(-2) > G.size(-1)
    if transpose:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transpose:
        X = X.mT
    return X


def split_muon_params(model):
    """Muon = 2D+ weight matrices that are NOT embeddings/norms; AdamW = everything else
    (1D params: norm weights, biases, scalars; plus any embedding/norm matrices)."""
    muon, adamw = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        nl = n.lower()
        if p.ndim >= 2 and not any(k in nl for k in ("embed", "norm")):
            muon.append(p)
        else:
            adamw.append(p)
    return muon, adamw


class Muon(torch.optim.Optimizer):
    """Combined Muon + AdamW. Each param_group carries `use_muon` (bool) and its own `lr`;
    groups may also carry `lr_scale` for lr_sched. Muon groups: momentum, weight_decay, ns_steps,
    nesterov. AdamW groups: betas, eps, weight_decay."""

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["use_muon"]:
                lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
                ns, nesterov = group["ns_steps"], group.get("nesterov", True)
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    buf = st["momentum_buffer"]
                    buf.lerp_(g, 1 - mom)                       # EMA momentum
                    g = g.lerp_(buf, mom) if nesterov else buf  # nesterov lookahead
                    u = zeropower_via_newtonschulz5(g.reshape(g.size(0), -1), steps=ns).reshape(p.shape)
                    if wd != 0:
                        p.mul_(1 - lr * wd)                     # decoupled weight decay
                    if group.get("adjust_lr", "match_rms_adamw") == "match_rms_adamw":
                        # RMS-match the update to AdamW so muon_lr lives on the SAME scale as adamw_lr
                        # (Moonshot "Muon is Scalable"); ~0.2*sqrt(max fan) makes per-elem RMS ~ Adam's.
                        scale = 0.2 * max(p.size(0), p.size(1)) ** 0.5
                    else:
                        scale = max(1.0, p.size(0) / p.size(1)) ** 0.5   # classic Keller-Jordan (muon_lr ~0.02)
                    p.add_(u.type_as(p), alpha=-lr * scale)
            else:
                lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    m, v = st["exp_avg"], st["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1 - b2)
                    bc1 = 1 - b1 ** st["step"]
                    bc2 = 1 - b2 ** st["step"]
                    if wd != 0:
                        p.mul_(1 - lr * wd)
                    denom = (v.sqrt() / (bc2 ** 0.5)).add_(eps)
                    p.addcdiv_(m, denom, value=-lr / bc1)
        return loss
