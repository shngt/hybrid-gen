"""Test 4: nonlinear MLP probe for occ volume fraction vs linear probe (R²=0.975).

Fits a 3-layer MLP (hidden 128) on frozen triplet latents to predict
occ_volume_fraction, and compares R² to the existing linear probe.

Usage:
    python eval/eval_mlp_probe.py \
        --latent_dir output/latents/chairs_both_dcgan \
        --data_dir   /mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz \
        --val_csv    /mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz/shapenet_val.csv
"""

import argparse
import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


def load_latents_and_targets(latent_dir, split, occ_res=64):
    d = torch.load(f'{latent_dir}/{split}_latents.pt', map_location='cpu', weights_only=False)
    latents = d['latents'].float().numpy()
    paths   = d['paths']

    targets, valid_mask = [], []
    key = f'occ_grid_{occ_res}'
    for p in paths:
        if Path(p).exists():
            npz = np.load(p)
            if key in npz:
                targets.append(npz[key].astype(bool).mean())
                valid_mask.append(True)
                continue
        targets.append(0.0)
        valid_mask.append(False)

    valid_mask = np.array(valid_mask)
    return latents[valid_mask], np.array(targets)[valid_mask]


class MLP3(nn.Module):
    def __init__(self, in_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--latent_dir', required=True)
    parser.add_argument('--data_dir',   required=True)
    parser.add_argument('--val_csv',    default=None)
    parser.add_argument('--train_csv',  default=None)
    parser.add_argument('--device',     default='cpu')
    args = parser.parse_args()

    data_dir = args.data_dir
    val_csv   = args.val_csv   or str(Path(data_dir) / 'shapenet_val.csv')
    train_csv = args.train_csv or str(Path(data_dir) / 'shapenet_train.csv')

    print('Loading latents...')
    X_tr, y_tr   = load_latents_and_targets(args.latent_dir, 'train')
    X_val, y_val = load_latents_and_targets(args.latent_dir, 'val')
    print(f'Train: {len(X_tr)}  Val: {len(X_val)}')

    # ── Linear probe (Ridge) ────────────────────────────────────────────────
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_tr, y_tr)
    y_pred_lin = ridge.predict(X_val)
    r2_linear = r2_score(y_val, y_pred_lin)
    print(f'Linear probe R²: {r2_linear:.4f}')

    # ── MLP probe ───────────────────────────────────────────────────────────
    device = torch.device(args.device)
    model = MLP3(X_tr.shape[1], hidden=128).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    Xt = torch.from_numpy(X_tr).float().to(device)
    yt = torch.from_numpy(y_tr).float().to(device)
    Xv = torch.from_numpy(X_val).float().to(device)
    yv = torch.from_numpy(y_val).float()

    best_r2, best_ep = -999, 0
    for ep in range(500):
        model.train()
        opt.zero_grad()
        loss = nn.MSELoss()(model(Xt), yt)
        loss.backward()
        opt.step()

        if (ep + 1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(Xv).cpu().numpy()
            r2 = r2_score(yv.numpy(), pred)
            if r2 > best_r2:
                best_r2, best_ep = r2, ep + 1
            print(f'  ep{ep+1:4d}  val R²={r2:.4f}')

    print(f'\nMLP probe best val R²: {best_r2:.4f} (ep{best_ep})')
    print(f'Linear probe val R²:   {r2_linear:.4f}')
    print(f'Delta (MLP - linear):  {best_r2 - r2_linear:+.4f}')

    result = {
        'r2_linear': r2_linear,
        'r2_mlp': best_r2,
        'r2_delta': best_r2 - r2_linear,
        'n_train': len(X_tr),
        'n_val': len(X_val),
        'latent_dir': args.latent_dir,
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
