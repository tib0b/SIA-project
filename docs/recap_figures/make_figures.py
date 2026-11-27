"""Generates every explanatory figure of the recap (except the Spheres demo).

Run:  python make_figures.py
Needs: numpy scipy matplotlib networkx scikit-learn ripser persim
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import Circle, Ellipse, Polygon
from persim import bottleneck
from ripser import ripser
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial.distance import cdist
from sklearn.datasets import make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, Isomap, trustworthiness
from sklearn.neighbors import kneighbors_graph

OUT = Path(__file__).parent
BLUE, ORANGE, GREEN, RED, GREY = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9a9a9a"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def bare(ax, equal=True):
    ax.set_xticks([]), ax.set_yticks([])
    if equal:
        ax.set_aspect("equal", "datalim")


def noisy_circle(n=40, noise=0.08, seed=3):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 2 * np.pi, n))
    return np.c_[np.cos(t), np.sin(t)] + rng.normal(0, noise, (n, 2))


# ---------------------------------------------------------------- Chapter 1
def ch1_manifold():
    X, t = make_swiss_roll(1500, random_state=0)
    P = X[:, [0, 2]]
    G = kneighbors_graph(P, 8, mode="distance")
    a = int(np.argmin(np.linalg.norm(P - [0.5, -6.0], axis=1)))
    # b: close to a in straight line, but on another turn of the roll
    d_e = np.linalg.norm(P - P[a], axis=1)
    far = np.abs(t - t[a]) > 4
    b = int(np.where(far)[0][np.argmin(d_e[far])])
    d, pred = dijkstra(G, directed=False, indices=a, return_predecessors=True)
    path = [b]
    while path[-1] != a:
        path.append(pred[path[-1]])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].scatter(*P.T, c=t, s=5)
    ax[0].plot(*P[[a, b]].T, "--", c=RED, lw=2.5, label=f"Euclidean = {d_e[b]:.1f}")
    ax[0].plot(*P[path].T, c="black", lw=2, label=f"geodesic ≈ {d[b]:.1f}")
    ax[0].scatter(*P[[a, b]].T, c="white", edgecolors="black", s=60, zorder=5)
    ax[0].legend(loc="upper right", fontsize=9), ax[0].set_title("Swiss roll seen from the side (height ignored)")
    bare(ax[0])
    ax[1].scatter(t, X[:, 1], c=t, s=5)
    ax[1].scatter(t[[a, b]], X[[a, b], 1], c="white", edgecolors="black", s=60, zorder=5)
    ax[1].set_title("The same data 'unrolled' (intrinsic coordinates)")
    ax[1].set_xlabel("position along the roll"), ax[1].set_ylabel("height")
    save(fig, "ch1_manifold.png")


def ch1_dimred():
    X, t = make_swiss_roll(1000, noise=0.05, random_state=0)
    methods = [("PCA (linear)", PCA(2)), ("Isomap (geodesic)", Isomap(n_neighbors=10)),
               ("t-SNE (local)", TSNE(random_state=0, perplexity=30))]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    for a, (name, m) in zip(ax, methods):
        Z = m.fit_transform(X)
        a.scatter(*Z.T, c=t, s=5)
        a.set_title(f"{name}\ntrustworthiness(k=10) = {trustworthiness(X, Z, n_neighbors=10):.3f}")
        bare(a)
    save(fig, "ch1_dimred.png")


def ch1_contrastive():
    rng = np.random.default_rng(0)
    cols = plt.cm.tab10(np.repeat(np.arange(6), 12))
    base = np.repeat(np.arange(6) * np.pi / 3, 12)
    cases = [("Collapse\nperfect alignment, no uniformity", 0.3 + rng.normal(0, .02, 72)),
             ("Uniform, not aligned\npositives scattered", rng.uniform(0, 2 * np.pi, 72)),
             ("Aligned AND uniform\nwhat we want", base + rng.normal(0, .07, 72))]
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.7))
    for a, (name, th) in zip(ax, cases):
        a.add_patch(Circle((0, 0), 1, fill=False, color=GREY))
        r = 1 + rng.normal(0, .015, 72)
        a.scatter(r * np.cos(th), r * np.sin(th), c=cols, s=22)
        a.set_title(name), a.set_xlim(-1.2, 1.2), a.set_ylim(-1.2, 1.2), a.axis("off")
        a.set_aspect("equal")
    fig.suptitle("Points of the same colour are positive pairs (views of the same item)", y=0.02, fontsize=9)
    save(fig, "ch1_alignment_uniformity.png")


# ---------------------------------------------------------------- Chapter 2
def ch2_experts():
    x = np.linspace(-5, 7, 600)
    g = lambda m, s: np.exp(-.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    m1, s1, m2, s2 = -1.0, 1.4, 3.0, 0.5
    prec = 1 / s1**2 + 1 / s2**2
    mp, sp = (m1 / s1**2 + m2 / s2**2) / prec, np.sqrt(1 / prec)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for a, (name, y) in zip(ax, [(f"Product of experts: N({mp:.2f}, {sp:.2f}²)", g(mp, sp)),
                                  ("Mixture of experts: ½ q₁ + ½ q₂", .5 * g(m1, s1) + .5 * g(m2, s2))]):
        a.plot(x, g(m1, s1), "--", c=BLUE, label="q(z | image): unsure")
        a.plot(x, g(m2, s2), "--", c=ORANGE, label="q(z | text): confident")
        a.plot(x, y, c="black", lw=2.2, label="joint posterior")
        a.set_title(name), a.set_xlabel("latent z")
    ax[0].legend(fontsize=8)
    save(fig, "ch2_poe_moe.png")


def ch2_contrastive_matrix():
    rng = np.random.default_rng(2)
    S = rng.uniform(0.05, 0.3, (5, 5)) + np.diag(rng.uniform(0.55, 0.65, 5))
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.imshow(S, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{S[i, j]:.2f}", ha="center", va="center",
                    color="white" if S[i, j] > .55 else "black", fontsize=9)
    ax.set_xticks(range(5), [f"text {i+1}" for i in range(5)])
    ax.set_yticks(range(5), [f"image {i+1}" for i in range(5)])
    ax.set_title("CLIP training target (illustrative values)\nraise the diagonal, lower the rest")
    save(fig, "ch2_clip_matrix.png")


# ---------------------------------------------------------------- Chapter 3
def ch3_laplacian():
    G = nx.grid_2d_graph(1, 24)
    A = nx.to_numpy_array(G)
    L = np.diag(A.sum(1)) - A
    val, vec = np.linalg.eigh(L)
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)
    for a, k in zip(ax, [1, 4, 15]):
        a.stem(vec[:, k])
        a.set_title(f"eigenvector {k},  λ = {val[k]:.2f}"), a.set_xlabel("node on a path graph")
    save(fig, "ch3_laplacian_modes.png")


def ch3_oversmoothing():
    G = nx.karate_club_graph()
    A = nx.to_numpy_array(G, weight=None) + np.eye(len(G))
    D1 = np.diag(1 / A.sum(1))
    P = D1 @ A                       # random-walk averaging: easiest to visualise
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, len(G))
    pos = nx.spring_layout(G, seed=4)
    fig, ax = plt.subplots(1, 4, figsize=(11, 3))
    for a, k in zip(ax, [0, 2, 8, 40]):
        h = np.linalg.matrix_power(P, k) @ x
        nx.draw_networkx(G, pos, ax=a, node_color=h, cmap="coolwarm", vmin=-1, vmax=1,
                         node_size=70, with_labels=False, edge_color="#cccccc")
        a.set_title(f"after {k} layers\nstd of features = {h.std():.3f}"), a.axis("off")
    save(fig, "ch3_oversmoothing.png")


def ch3_wl():
    a = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))
    b = nx.cycle_graph(6)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    pa = {0: (-1.6, .8), 1: (-2.3, -.5), 2: (-.9, -.5), 3: (1.6, .8), 4: (.9, -.5), 5: (2.3, -.5)}
    for axx, G, pos, name in [(ax[0], a, pa, "Two triangles: β₀=2, β₁=2"),
                              (ax[1], b, nx.circular_layout(b), "One hexagon: β₀=1, β₁=1")]:
        nx.draw_networkx(G, pos, ax=axx, node_color=BLUE, node_size=250,
                         labels={i: "2" for i in G}, font_color="white")
        axx.set_title(name), axx.axis("off")
    fig.suptitle("1-WL cannot tell them apart (every node has degree 2); topology can", y=1.06)
    save(fig, "ch3_wl_failure.png")


# ---------------------------------------------------------------- Chapter 4
def mobius_add(x, y):
    xy, x2, y2 = x @ y, x @ x, y @ y
    return ((1 + 2 * xy + y2) * x + (1 - x2) * y) / (1 + 2 * xy + x2 * y2)


def geodesic(x, y, n=80):
    w = mobius_add(-x, y)
    r = np.linalg.norm(w)
    return np.array([mobius_add(x, np.tanh(s * np.arctanh(r)) * w / r) for s in np.linspace(0, 1, n)])


def ch4_poincare():
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.8))
    a = ax[0]
    a.add_patch(Circle((0, 0), 1, fill=False, color="black"))
    levels, angles = [0, .55, .82, .94], {(): 0.0}
    nodes = {(): np.zeros(2)}
    for depth in (1, 2, 3):
        for parent in [k for k in list(nodes) if len(k) == depth - 1]:
            for c in range(3):
                key = parent + (c,)
                ang = 2 * np.pi * (sum(k / 3 ** (i + 1) for i, k in enumerate(key)) + .5 / 3 ** depth)
                nodes[key] = levels[depth] * np.array([np.cos(ang), np.sin(ang)])
                g = geodesic(nodes[parent], nodes[key])
                a.plot(*g.T, c=GREY, lw=.9)
    for k, p in nodes.items():
        a.scatter(*p, s=[90, 45, 20, 8][len(k)], c=[[RED, ORANGE, GREEN, BLUE][len(k)]], zorder=3)
    a.set_title("A tree in the Poincaré disk\nroot at centre, leaves near the boundary")
    a.axis("off"), a.set_aspect("equal")
    b = ax[1]
    r = np.linspace(0, 10, 300)
    b.plot(r, 2 * np.pi * r, label="Euclidean circle: 2πr", c=BLUE)
    b.plot(r, 2 * np.pi * np.sinh(r), label="Hyperbolic circle: 2π sinh r", c=RED)
    b.plot(r, 2.0 ** r, "--", c="black", label="nodes at depth r in a binary tree: 2^r")
    b.set_yscale("log"), b.set_ylim(1, 1e5), b.set_xlabel("radius / depth r")
    b.set_ylabel("available room (log scale)"), b.legend(fontsize=8)
    b.set_title("Why trees fit: exponential room")
    save(fig, "ch4_poincare_tree.png")


def ch4_distances():
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    a = ax[0]
    a.add_patch(Circle((0, 0), 1, fill=False, color="black"))
    for (p, q), c in zip([((-.9, .15), (.15, .9)), ((-.6, -.6), (.75, -.45)), ((-.35, .1), (.35, .1))],
                         [RED, GREEN, BLUE]):
        p, q = np.array(p), np.array(q)
        a.plot(*geodesic(p, q).T, c=c, lw=2)
        a.plot(*np.c_[p, q], ":", c=c)
        a.scatter(*np.c_[p, q], c=c, s=25)
    a.set_title("Geodesics (solid) bend towards the centre\n(dotted = straight Euclidean segment)")
    a.axis("off"), a.set_aspect("equal")
    r = np.linspace(0, .999, 300)
    ax[1].plot(r, 2 * np.arctanh(r), c=RED, label="hyperbolic distance to origin: 2 artanh r")
    ax[1].plot(r, r, c=BLUE, label="Euclidean distance: r")
    ax[1].legend(fontsize=8), ax[1].set_xlabel("Euclidean norm r of the point")
    ax[1].set_title("The boundary is infinitely far away")
    save(fig, "ch4_geodesics.png")


# ---------------------------------------------------------------- Chapter 5
def ch5_simplices():
    pts = {0: [(0, 0)], 1: [(-.5, 0), (.5, 0)], 2: [(-.5, -.35), (.5, -.35), (0, .5)],
           3: [(-.55, -.35), (.45, -.45), (.05, .55), (.6, .05)]}
    fig, ax = plt.subplots(1, 4, figsize=(9, 2.4))
    for k, a in enumerate(ax):
        p = np.array(pts[k])
        if k == 2:
            a.add_patch(Polygon(p, color=BLUE, alpha=.3))
        if k == 3:
            for f in ([0, 1, 2], [1, 3, 2], [0, 1, 3]):
                a.add_patch(Polygon(p[f], color=BLUE, alpha=.22))
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                a.plot(*p[[i, j]].T, c=BLUE, ls="--" if (k == 3 and {i, j} == {0, 3}) else "-")
        a.scatter(*p.T, c="black", zorder=3)
        a.set_title(f"{k}-simplex\n{['vertex', 'edge', 'filled triangle', 'solid tetrahedron'][k]}")
        a.set_xlim(-.8, .8), a.set_ylim(-.65, .75), a.axis("off")
    save(fig, "ch5_simplices.png")


def draw_vr(a, X, eps):
    D = cdist(X, X)
    n = len(X)
    for i in range(n):
        a.add_patch(Circle(X[i], eps / 2, color=BLUE, alpha=.10, lw=0))
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] <= eps:
                for k in range(j + 1, n):
                    if D[i, k] <= eps and D[j, k] <= eps:
                        a.add_patch(Polygon(X[[i, j, k]], color=ORANGE, alpha=.18, lw=0))
                a.plot(*X[[i, j]].T, c="black", lw=.6)
    a.scatter(*X.T, s=12, c="black", zorder=3)


def ch5_filtration():
    X = noisy_circle()
    h0, h1 = ripser(X, maxdim=1)["dgms"]
    b, d = max(h1, key=lambda p: p[1] - p[0])
    scales = [0.15, round(float(b) + .03, 2), 1.1, round(float(d) + .12, 2)]
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.3))
    notes = ["many components", "the loop is born", "loop persists", "loop filled: it dies"]
    for a, e, note in zip(ax, scales, notes):
        draw_vr(a, X, e)
        ncomp = 1 + int(np.sum(h0[np.isfinite(h0[:, 1]), 1] > e))
        nloop = int(np.sum((h1[:, 0] <= e) & (h1[:, 1] > e)))
        a.set_title(f"ε = {e:.2f}: {note}\nβ₀ = {ncomp}, β₁ = {nloop}")
        bare(a), a.set_xlim(-1.5, 1.5), a.set_ylim(-1.5, 1.5)
    save(fig, "ch5_vr_filtration.png")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    y = 0
    for dim, (dg, c) in enumerate([(h0, BLUE), (h1, ORANGE)]):
        for bb, dd in sorted(dg.tolist(), key=lambda p: (p[0], p[1])):
            dd = min(dd, 2.0)
            ax[0].plot([bb, dd], [y, y], c=c, lw=1.4)
            y += 1
        ax[0].plot([], [], c=c, label=f"H{dim}")
    ax[0].legend(loc="lower right"), ax[0].set_title("Barcode (one bar per feature)")
    ax[0].set_xlabel("scale ε"), ax[0].set_yticks([])
    top = 2.0
    ax[1].plot([0, top], [0, top], c=GREY)
    f0 = np.where(np.isfinite(h0), h0, top - .05)
    ax[1].scatter(*f0.T, c=BLUE, s=18, label="H0 (top point = the component that never dies)")
    ax[1].scatter(*h1.T, c=ORANGE, s=35, marker="^", label="H1")
    ax[1].annotate("the circle", (b, d), (b + .45, d - .25), arrowprops=dict(arrowstyle="->"))
    ax[1].set_xlabel("birth"), ax[1].set_ylabel("death"), ax[1].legend(loc="lower right", fontsize=8)
    ax[1].set_title("Persistence diagram")
    save(fig, "ch5_barcode_diagram.png")


def ch5_mst():
    rng = np.random.default_rng(5)
    X = np.vstack([rng.normal(c, .22, (9, 2)) for c in [(0, 0), (2.2, .3), (1.0, 2.0)]])
    D = cdist(X, X)
    T = minimum_spanning_tree(D).tocoo()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    order = np.argsort(T.data)
    long = set(order[-2:])
    for k, (i, j) in enumerate(zip(T.row, T.col)):
        ax[0].plot(*X[[i, j]].T, c=RED if k in long else "black", lw=2.2 if k in long else 1)
    ax[0].scatter(*X.T, c=BLUE, zorder=3)
    ax[0].set_title("Minimum spanning tree\nred = the 2 edges that merge the 3 clusters"), bare(ax[0])
    w = np.sort(T.data)
    ax[1].bar(range(1, len(w) + 1), w, color=[BLUE] * (len(w) - 2) + [RED] * 2)
    ax[1].set_title("H0 death times = sorted MST edge lengths\nthe big gap reveals 3 clusters")
    ax[1].set_xlabel("merge number"), ax[1].set_ylabel("ε at which the merge happens")
    save(fig, "ch5_mst_h0.png")


def ch5_stability_images():
    clean, noisy = noisy_circle(60, 0.02, 1), noisy_circle(60, 0.12, 1)
    d1, d2 = ripser(clean)["dgms"][1], ripser(noisy)["dgms"][1]
    db = bottleneck(d1, d2)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    ax[0].scatter(*clean.T, c=BLUE, s=14, label="little noise")
    ax[0].scatter(*noisy.T, c=RED, s=14, marker="x", label="more noise")
    ax[0].legend(fontsize=8, loc="center"), bare(ax[0]), ax[0].set_title("Two samplings of a circle")
    ax[1].plot([0, 2], [0, 2], c=GREY)
    ax[1].scatter(*d1.T, c=BLUE), ax[1].scatter(*d2.T, c=RED, marker="x")
    ax[1].set_title(f"Their H1 diagrams\nbottleneck distance = {db:.3f}")
    ax[1].set_xlabel("birth"), ax[1].set_ylabel("death")
    # persistence image: (birth, persistence) -> weighted Gaussians on a grid
    gx, gy = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 2, 60))
    img = sum((d - b) * np.exp(-((gx - b) ** 2 + (gy - (d - b)) ** 2) / (2 * .08 ** 2)) for b, d in d2)
    ax[2].imshow(img, origin="lower", extent=[0, 1, 0, 2], aspect="auto", cmap="magma")
    ax[2].set_title("Persistence image of the noisy one\n(a fixed-size 60×60 array)")
    ax[2].set_xlabel("birth"), ax[2].set_ylabel("persistence (death − birth)")
    fig.tight_layout()
    save(fig, "ch5_stability_image.png")


# ---------------------------------------------------------------- Chapter 6
def ch6_pairing():
    X = np.array([[0, 0], [.5, .3], [.2, .8], [2.6, .2], [3.1, .7], [2.7, 1.0]])
    Z = np.array([[0, 0], [2.0, .35], [.3, .8], [1.2, .95], [3.0, .8], [2.6, 1.0]])   # point 1 misplaced
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    DX, DZ = cdist(X, X), cdist(Z, Z)
    T = minimum_spanning_tree(DX).tocoo()
    for a, P, D, name in [(ax[0], X, DX, "Input space: MST edges define π^X"),
                          (ax[1], Z, DZ, "Bad latent space: same index pairs")]:
        for i, j in zip(T.row, T.col):
            bad = abs(DZ[i, j] - DX[i, j]) > .4 and P is Z
            a.plot(*P[[i, j]].T, c=RED if bad else "black")
            m = P[[i, j]].mean(0)
            a.text(*m, f"{D[i, j]:.1f}", fontsize=8, color=RED if bad else "black",
                   bbox=dict(fc="white", ec="none", pad=.5))
        a.scatter(*P.T, c=[BLUE] * 3 + [ORANGE] * 3, s=90, zorder=3)
        for k, p in enumerate(P):
            a.annotate(str(k), p, color="white", ha="center", va="center", fontsize=8, zorder=4)
        a.set_title(name), bare(a)
    save(fig, "ch6_pairing.png")


# ---------------------------------------------------------------- Chapter 7
V = np.array([[0, 1.0], [0.1, 0], [1.2, .5], [2.3, 1.0], [2.4, 0], [3.6, .5]])
EDGES = [[0, 1, 2], [2, 3, 4], [4, 5]]


def incidence(n, edges):
    H = np.zeros((n, len(edges)))
    for j, e in enumerate(edges):
        H[e, j] = 1
    return H


def labels(a, pos):
    for k, p in enumerate(pos):
        a.annotate(f"v{k+1}", p, color="white", ha="center", va="center", fontsize=8, zorder=6)


def ch7_hypergraph():
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.1), gridspec_kw={"width_ratios": [1.3, .8, 1.3, 1.3]})
    a = ax[0]
    for (c, w, h, ang), col, name in zip([((.45, .5), 2.0, 1.55, 0), ((1.95, .5), 2.0, 1.55, 0),
                                          ((3.0, .25), 1.85, .75, 22)], [BLUE, ORANGE, GREEN], ["e1", "e2", "e3"]):
        a.add_patch(Ellipse(c, w, h, angle=ang, color=col, alpha=.22))
        a.text(c[0], c[1] + (.95 if name != "e3" else .7), name, color=col, weight="bold", ha="center")
    a.scatter(*V.T, s=250, c="black", zorder=5), labels(a, V)
    a.set_title("Hypergraph (hyperedges = sets)")
    H = incidence(6, EDGES)
    b = ax[1]
    b.imshow(H, cmap="Blues", vmin=0, vmax=1.4)
    for i in range(6):
        for j in range(3):
            b.text(j, i, int(H[i, j]), ha="center", va="center")
    b.set_xticks(range(3), ["e1", "e2", "e3"]), b.set_yticks(range(6), [f"v{i+1}" for i in range(6)])
    b.set_title("Incidence matrix H")
    c = ax[2]
    for e in EDGES:
        for i in e:
            for j in e:
                if i < j:
                    c.plot(*V[[i, j]].T, c="black")
    c.scatter(*V.T, s=250, c="black", zorder=5), labels(c, V)
    c.set_title("Clique expansion (lossy)")
    d = ax[3]
    E = np.array([V[e].mean(0) + [0, 1.5] for e in EDGES])
    for j, e in enumerate(EDGES):
        for i in e:
            d.plot(*np.c_[V[i], E[j]], c=[BLUE, ORANGE, GREEN][j])
    d.scatter(*E.T, s=280, marker="s", c=[BLUE, ORANGE, GREEN], zorder=5)
    for j, p in enumerate(E):
        d.annotate(f"e{j+1}", p, color="white", ha="center", va="center", fontsize=8, zorder=6)
    d.scatter(*V.T, s=250, c="black", zorder=5), labels(d, V)
    d.set_title("Star expansion (lossless, bipartite)")
    for a in (ax[0], ax[2], ax[3]):
        a.set_aspect("equal", "datalim"), a.axis("off")
    ax[0].set_xlim(-.6, 4.1), ax[0].set_ylim(-.6, 1.7)
    save(fig, "ch7_hypergraph.png")


def ch7_unig():
    H = incidence(6, EDGES)
    PE = H.T / H.T.sum(1, keepdims=True)
    P = np.vstack([np.eye(6), PE])
    Pbin = np.vstack([np.eye(6), H.T])
    PTn = Pbin.T / Pbin.T.sum(1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
    names_v = [f"v{i+1}" for i in range(6)]
    names_p = names_v + ["e1", "e2", "e3"]
    for a, M, rows, cols, title in [
        (ax[0], P, names_p, names_v, "Forward: P  (9 × 6), rows sum to 1\nH⁰ = P X"),
        (ax[1], PTn, names_v, names_p, "Reverse: row-normalised Pᵀ  (6 × 9)\nY = P̂ᵀ H⁽ˡ⁾")]:
        a.imshow(M, cmap="Blues", vmin=0, vmax=1.3)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j]:
                    a.text(j, i, f"{M[i, j]:.2f}".rstrip("0").rstrip("."), ha="center", va="center", fontsize=8)
        a.set_xticks(range(len(cols)), cols), a.set_yticks(range(len(rows)), rows), a.set_title(title)
    ax[0].axhline(5.5, c=RED, lw=2), ax[1].axvline(5.5, c=RED, lw=2)
    save(fig, "ch7_unig_matrices.png")


def ch7_multimodal_hyperedges():
    rng = np.random.default_rng(11)
    img = np.vstack([rng.normal(c, .25, (4, 2)) for c in [(0, 0), (1.9, 0), (1.0, 1.6)]])
    txt = img.copy()
    txt[[3, 4]] = [[1.75, .35], [.15, .35]]     # text disagrees with image on samples 3 and 4
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    Hs = []
    for a, X, name, col in [(ax[0], img, "image feature space", BLUE), (ax[1], txt, "text feature space", ORANGE)]:
        D = cdist(X, X)
        H = incidence(len(X), [np.argsort(D[i])[:3].tolist() for i in range(len(X))])
        Hs.append(H)
        for i in [3, 4, 8]:
            m = np.where(H[:, i])[0]
            if len(m) >= 3:
                a.add_patch(Polygon(X[m], closed=True, color=col, alpha=.25))
        a.scatter(*X.T, s=170, c=[RED if k in (3, 4) else "black" for k in range(12)], zorder=3)
        for k, p in enumerate(X):
            a.annotate(str(k), p, color="white", ha="center", va="center", fontsize=7, zorder=4)
        a.set_title(f"{name}\n(hyperedges of 3, 4, 8 shaded)"), bare(a)
    M = np.hstack(Hs)
    ax[2].imshow(M, cmap="Greys", aspect="auto"), ax[2].axvline(11.5, c=RED, lw=2)
    ax[2].set_title("H = [H_image | H_text]\n12 samples × 24 hyperedges")
    ax[2].set_xlabel("hyperedge"), ax[2].set_ylabel("sample")
    save(fig, "ch7_multimodal_hyperedges.png")


if __name__ == "__main__":
    for f in [ch1_manifold, ch1_dimred, ch1_contrastive, ch2_experts, ch2_contrastive_matrix,
              ch3_laplacian, ch3_oversmoothing, ch3_wl, ch4_poincare, ch4_distances, ch5_simplices,
              ch5_filtration, ch5_mst, ch5_stability_images, ch6_pairing, ch7_hypergraph, ch7_unig,
              ch7_multimodal_hyperedges]:
        f()
