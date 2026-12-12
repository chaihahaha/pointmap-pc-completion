#!/usr/bin/env python3
"""Parse the two small-model training logs and plot per-epoch validation metrics."""
import os, re, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = {
    'PointSea (depth)': os.path.join(ROOT, 'logs/pointsea_small.log'),
    'Dense PointMap': os.path.join(ROOT, 'logs/densemap_small.log'),
}

def parse(path):
    s = open(path, encoding='utf-8', errors='ignore').read()
    parts = re.split(r'\[Epoch (\d+)/30\] EpochTime', s)
    out = {}
    for i in range(1, len(parts), 2):
        ep = int(parts[i]); body = parts[i + 1]
        m = re.search(r'Overall\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)', body)
        if m:
            out[ep] = tuple(float(x) for x in m.groups())
    return out

data = {k: parse(v) for k, v in LOGS.items()}
rows = []
for name, d in data.items():
    for ep, (cd, dcd, f1) in sorted(d.items()):
        rows.append([name, ep, cd, dcd, f1])
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
with open(os.path.join(ROOT, 'results/val_metrics.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['method', 'epoch', 'CD_L1_x1000', 'DCD', 'F1']); w.writerows(rows)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
metrics = [('CD_L1_x1000', 'CD (Euclidean, ×1000) ↓', 0),
           ('DCD', 'DCD ↓', 1),
           ('F1', 'F1@1% ↑', 2)]
colors = {'PointSea (depth)': 'tab:orange', 'Dense PointMap': 'tab:blue'}
for ax, (key, label, idx) in zip(axes, metrics):
    for name, d in data.items():
        eps = sorted(d)
        vals = [d[e][idx] for e in eps]
        ax.plot(eps, vals, marker='o', ms=3, lw=1.4, color=colors[name], label=name)
        best_e = min(eps, key=lambda e: d[e][0]) if key == 'CD_L1_x1000' else None
        if best_e is not None:
            ax.axvline(best_e, color=colors[name], ls=':', lw=1, alpha=0.8)
            ax.annotate(f'best CD ep{best_e}', (best_e, d[best_e][idx]),
                        textcoords='offset points', xytext=(4, 8), fontsize=8,
                        color=colors[name])
    ax.set_xlabel('epoch'); ax.set_ylabel(label); ax.grid(alpha=0.25)
    ax.set_xticks(range(0, 31, 5))
axes[0].legend(fontsize=9)
fig.suptitle('Completion3D val (800 shapes), small 5.05M model, 30 epochs', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(ROOT, 'imgs/val_cd_curves.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=160)
print('saved', out)
for name, d in data.items():
    eps = sorted(d)
    best = min(eps, key=lambda e: d[e][0])
    last5 = [d[e][0] for e in eps[-5:]]
    print(f'{name}: best CD ep{best} {d[best][0]:.4f} | last5 mean {np.mean(last5):.3f} std {np.std(last5):.3f} | final CD {d[eps[-1]][0]:.4f}')
