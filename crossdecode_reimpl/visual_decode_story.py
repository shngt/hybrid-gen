"""Qualitative figures for the research-story page (notes/figures/), in visual_decode.py's style.

Checkpoints: shp_v2_sdf1 (SDF-only) vs joint_nvf_v1 (joint: SDF head + point head), both ep 999.
Panels: GT surface points | SDF-only mesh | joint SDF mesh [| joint point head (SDF-seeded projection)].
Meshes: marching cubes 128^3, all components kept. Titles carry each model's per-shape near-surface
occupancy IoU from gain_nocross.py (16k near queries).

Shape selection (deterministic, not hand-picked):
  chair          : val chair whose per-shape joint-minus-SDF near-IoU gain is closest to the chair mean
  cap, bathtub   : the 2 val shapes per category with the highest sheet (both_out) fraction, delta 0.0025
  python visual_decode_story.py      # from crossdecode_reimpl/, needs a GPU
"""
import csv, glob, os
import numpy as np, torch, trimesh
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from skimage.measure import marching_cubes
from models import autoencoder as A
from recon_gt_reimpl import build_grid

DEV = 'cuda'
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(os.environ.get('SCRATCH', ''), 'rotsync/shapenet_v2_sdf')
OUTD = os.path.join(REPO, 'crossdecode_reimpl/output')
FIG = os.path.join(REPO, 'notes/figures')
NV = 15000
CAT = {'chair': '03001627', 'cap': '02954340', 'bathtub': '02808440'}


def rows(pattern):
    return [r for f in glob.glob(os.path.join(OUTD, 'analysis', pattern)) for r in csv.DictReader(open(f))]


def iou(r, m):
    tp, fp, fn = (int(r[f'{m}_all_{k}']) for k in ('tp', 'fp', 'fn')); return tp / max(tp + fp + fn, 1)


def pick():
    G = {(r['synset'], r['id']): r for r in rows('gain_nocross/gain_shard*.csv')}
    N = {(r['synset'], r['id']): r for r in rows('no_crossing/no_crossing_shard*.csv')}
    chairs = [k for k in G if k[0] == CAT['chair']]
    gain = {k: iou(G[k], 'joint') - iou(G[k], 'sdf') for k in chairs}
    mu = np.mean(list(gain.values()))
    sel = [('chair', min(chairs, key=lambda k: abs(gain[k] - mu)), False)]
    for name in ('cap', 'bathtub'):
        ks = sorted((k for k in N if k[0] == CAT[name]), key=lambda k: -float(N[k]['both_out_0.0025']))[:2]
        sel += [(f'{name}{i + 1}', k, True) for i, k in enumerate(ks)]
    return sel, G, N


def load(name, run):
    m = A.__dict__[name](pc_size=8192).to(DEV).eval()
    m.load_state_dict(torch.load(f'{OUTD}/{run}/checkpoint-999.pth', map_location='cpu', weights_only=False)['model'], strict=True)
    return m


@torch.no_grad()
def lat(m, s): return m.learn(m.encode(s)['x'])


@torch.no_grad()
def sdf_grid(m, x, res=128, chunk=64 ** 3):
    g = build_grid(res)
    return torch.cat([m.decode('sdf', x, g[i:i + chunk][None]).squeeze(-1) for i in range(0, g.shape[0], chunk)], 1)[0], g


def mesh(vol, res=128):
    v = vol.reshape(res, res, res).cpu().numpy()
    if v.min() >= 0 or v.max() <= 0: return None
    vv, f, _, _ = marching_cubes(v, 0.0); return vv / (res - 1) * 2 - 1, f


@torch.no_grad()
def point_head(m, x, sdf, g, shell=0.07, chunk=60000):
    # SDF-seeded projection (as visual_decode.py): seeds = grid points in the |sdf|<shell band, two pc steps
    p = g[sdf.abs() < shell][None]
    disp = lambda q: torch.cat([m.decode('pc', x, q[:, i:i + chunk]) for i in range(0, q.shape[1], chunk)], 1)
    p = p + disp(p); p = p + disp(p); return p[0].cpu().numpy()


def render(tag, key, panels, path):
    gt = panels[0][2]
    P = np.stack([gt[:, 0], gt[:, 2], -gt[:, 1]], 1)
    ctr = (P.max(0) + P.min(0)) / 2; half = (P.max(0) - P.min(0)).max() / 2 * 1.08
    fig = plt.figure(figsize=(3.6 * len(panels), 3.9))
    for j, (t, kind, d, c) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), j + 1, projection='3d')
        if kind == 'mesh' and d is not None:
            v, f = d
            ax.plot_trisurf(v[:, 0], v[:, 2], -v[:, 1], triangles=f, color=c, edgecolor='none', linewidth=0, antialiased=False, shade=True)
        elif kind == 'cloud':
            ax.scatter(d[:, 0], d[:, 2], -d[:, 1], s=1.8, c=c, alpha=0.55, linewidths=0)
        ax.set_axis_off(); ax.set_box_aspect((1, 1, 1))
        for k, setl in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)): setl(ctr[k] - half, ctr[k] + half)
        ax.view_init(elev=20, azim=45); ax.set_title(t, fontsize=10)
    fig.suptitle(f'{tag}: {key[0]}/{key[1]}', fontsize=9, y=0.99)
    plt.subplots_adjust(left=0.0, right=1.0, top=0.86, bottom=0.0, wspace=0.0)
    plt.savefig(path, dpi=135); plt.close(fig); print('saved', path, flush=True)


def main():
    os.makedirs(FIG, exist_ok=True)
    sel, G, N = pick()
    ms = load('point_vec1024x32_dim1024_depth24_nb', 'shp_v2_sdf1')
    mj = load('point_vec1024x32_dim1024_depth24_nb_joint_pc', 'joint_nvf_v1')
    rng = np.random.default_rng(0)
    for tag, key, with_pc in sel:
        surf = np.load(os.path.join(DB, key[0], key[1] + '.npz'))['surface_points'].astype(np.float32)
        sin = torch.from_numpy(surf[rng.choice(len(surf), 8192, replace=False)])[None].to(DEV)
        gt = surf[rng.choice(len(surf), NV, replace=False)]
        xs, xj = lat(ms, sin), lat(mj, sin)
        vs, _ = sdf_grid(ms, xs); vj, g = sdf_grid(mj, xj)
        r = G[key]; sheet = float(N[key]['both_out_0.0025'])
        has_inside = int(r['sdf_all_tp']) + int(r['sdf_all_fn']) > 0       # GT occupancy positives exist
        lab = (lambda mm: f'IoU {iou(r, mm):.3f}') if has_inside else (lambda mm: 'IoU n/a (GT: no inside)')
        panels = [(f'GT (sheet frac {sheet:.2f})', 'cloud', gt, '0.4'),
                  (f'SDF-only  {lab("sdf")}', 'mesh', mesh(vs), '#3b7dd8'),
                  (f'joint SDF  {lab("joint")}', 'mesh', mesh(vj), '#2f8f5b')]
        if with_pc:
            p = point_head(mj, xj, vj, g); p = p[np.linalg.norm(p, axis=1) <= 1.05]
            panels.append(('joint point head', 'cloud', p[rng.choice(len(p), min(NV, len(p)), replace=False)], '#2f8f5b'))
        name = f'{tag}_sdf_vs_joint' + ('_vs_pointhead' if with_pc else '') + '.png'
        render(tag, key, panels, os.path.join(FIG, name))


if __name__ == '__main__':
    main()
