"""Small teaching demo: plain autoencoder vs topological autoencoder on 'Spheres'.

Not a reproduction of Moor et al. (2020): no hyper-parameter search, one seed.
Run:  python topoae_demo.py        (needs numpy, scipy, matplotlib, torch)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.sparse.csgraph import minimum_spanning_tree
from torch import nn

OUT = Path(__file__).parent


def make_spheres(n_inner=500, d=100, n_spheres=10, r=5.0, seed=0):
    """10 small spheres inside one big sphere, all living in R^(d+1)."""
    rng = np.random.default_rng(seed)

    def sphere(n, radius):
        p = rng.normal(size=(n, d + 1))
        return radius * p / np.linalg.norm(p, axis=1, keepdims=True)

    shifts = rng.normal(0, 10 / np.sqrt(d), size=(n_spheres, d + 1))
    X = [sphere(n_inner, r) + s for s in shifts]
    X.append(sphere(n_inner * n_spheres, 5 * r))      # enclosing sphere = half the data
    y = np.concatenate([np.full(len(p), i) for i, p in enumerate(X)])
    return torch.tensor(np.vstack(X), dtype=torch.float32), torch.tensor(y)


def mst_edges(dist):
    """0-dim persistence pairing of a Vietoris-Rips filtration = MST edges."""
    tree = minimum_spanning_tree(dist.detach().numpy()).tocoo()
    return torch.from_numpy(tree.row).long(), torch.from_numpy(tree.col).long()


def topo_loss(dx, dz):
    loss = 0.0
    for i, j in (mst_edges(dx), mst_edges(dz)):       # X->Z term, then Z->X term
        loss = loss + 0.5 * ((dx[i, j] - dz[i, j]) ** 2).sum()
    return loss


def mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU()]
    return nn.Sequential(*layers[:-2])                # no norm/activation on the output


def train(X, lam, epochs=40, batch=28, seed=1):
    torch.manual_seed(seed)
    enc, dec = mlp([101, 32, 32, 2]), mlp([2, 32, 32, 101])
    scale = nn.Parameter(torch.ones(1))               # learnable latent scale
    params = [*enc.parameters(), *dec.parameters(), scale]
    opt = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-5)
    diameter = torch.cdist(X[::5], X[::5]).max()      # brings input distances to ~[0,1]
    for _ in range(epochs):
        for idx in torch.randperm(len(X)).split(batch):
            if len(idx) < batch:
                continue
            x = X[idx]
            z = enc(x)
            loss = ((dec(z) - x) ** 2).mean()
            if lam > 0:
                dx = torch.cdist(x, x) / diameter
                dz = torch.cdist(z, z) / scale.abs()
                loss = loss + lam * topo_loss(dx, dz)
            opt.zero_grad()
            loss.backward()
            opt.step()
    enc.eval(), dec.eval()
    with torch.no_grad():
        z = enc(X)
        mse = ((dec(z) - X) ** 2).mean().item()
    return z.numpy(), mse


def nesting_score(z, y):
    """Fraction of outer-sphere points farther from the centre than the median inner point."""
    inner, outer = z[y < 10], z[y == 10]
    c = inner.mean(0)
    return float((np.linalg.norm(outer - c, axis=1)
                  > np.median(np.linalg.norm(inner - c, axis=1))).mean())


if __name__ == "__main__":
    X, y = make_spheres()
    y = y.numpy()
    results = [("Plain autoencoder (λ = 0)", *train(X, 0.0)),
               ("Topological autoencoder (λ = 1)", *train(X, 1.0))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, (name, z, mse) in zip(axes, results):
        ax.scatter(*z[y == 10].T, s=2, c="#b0b0b0", label="enclosing sphere")
        ax.scatter(*z[y < 10].T, s=2, c=y[y < 10], cmap="tab10", vmin=0, vmax=9)
        ax.set_title(f"{name}\nreconstruction MSE = {mse:.3f}", fontsize=11)
        ax.set_aspect("equal", "datalim"), ax.set_xticks([]), ax.set_yticks([])
        print(name, "mse", round(mse, 4), "nesting", round(nesting_score(z, y), 3))
    axes[0].legend(loc="upper right", fontsize=8, markerscale=4)
    fig.suptitle("2D latent spaces of Spheres (grey = outer sphere, colours = 10 inner spheres)")
    fig.tight_layout()
    fig.savefig(OUT / "ch6_spheres_demo.png", dpi=150)
