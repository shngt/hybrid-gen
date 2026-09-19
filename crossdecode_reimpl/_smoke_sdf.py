"""One-GPU smoke test: new data + fixed split + SDF-only model forward/backward."""
import torch, torch.nn.functional as F
from utils.objaverse import Objaverse
from models import autoencoder
DD = "/scratch/09030/shngt/rotsync/shapenet_v2_sdf"
tr = Objaverse(split='train', sdf_sampling=True, sdf_size=1024, surface_sampling=True, surface_size=8192, dataset_folder=DD)
va = Objaverse(split='val',   sdf_sampling=True, sdf_size=1024, surface_sampling=True, surface_size=8192, dataset_folder=DD)
print(f"split: train {len(tr)}  val {len(va)}  total {len(tr)+len(va)}")
import sys
BS = int(sys.argv[1]) if len(sys.argv) > 1 else 64
b = [tr[i] for i in range(BS)]
points  = torch.stack([x[0] for x in b]).cuda()
labels  = torch.stack([x[1] for x in b]).cuda()
surface = torch.stack([x[2] for x in b]).cuda()
print("batch:", points.shape, labels.shape, surface.shape)
m = autoencoder.point_vec1024x32_dim1024_depth24_nb(pc_size=8192).cuda().train()
print("params(M):", round(sum(p.numel() for p in m.parameters())/1e6, 1))
points_all = torch.cat([points, surface], dim=1)
out = m(surface, points_all, decoder_names=['sdf'])
sdf = out['outputs']['sdf'].squeeze(-1)
lv = F.l1_loss(sdf[:, :1024], labels[:, :1024])
ln = F.l1_loss(sdf[:, 1024:2048], labels[:, 1024:2048])
ls = sdf[:, 2048:].abs().mean()
loss = lv + 10*ln + ls
loss.backward()
gnorm = sum(p.grad.norm().item()**2 for p in m.parameters() if p.grad is not None) ** 0.5
mem = torch.cuda.max_memory_allocated()/1e9
print(f"forward/backward OK: loss {loss.item():.4f} (vol {lv.item():.3f} near {ln.item():.3f} surf {ls.item():.3f}) gradnorm {gnorm:.2f} peakmem {mem:.1f}GB @batch{BS}")
print("SMOKE TEST PASSED")
