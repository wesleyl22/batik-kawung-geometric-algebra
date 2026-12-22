import json
import numpy as np
import matplotlib.pyplot as plt
from ga2d import MV, unit, rotate, reflect, translate, signed_area
from kawung import quarter_arc, petal_from_quarter, flip, concat, flower, build_pattern, E1_AXIS, E2_AXIS
from render import draw_poly, draw_dots, setup, save, SOGAN_DARK, SOGAN_MID, CREAM
from matplotlib.patches import Circle

A, B, M = 0.42, 0.24, 32
OUT = "../figures"


def fig_seed_to_petal():
    q = quarter_arc(A, B, M)
    q2 = flip(reflect(q, E2_AXIS))
    upper = concat(q, MV.vector(q2.x[1:], q2.y[1:]))
    full = petal_from_quarter(q)
    fig, axs = plt.subplots(1, 3, figsize=(3.45, 1.15))
    lim = (-0.5, 0.5, -0.27, 0.27)
    titles = ["(a) seed arc", "(b) mirror in $e_2$ line", "(c) mirror in $e_1$ line"]
    for ax, t in zip(axs, titles):
        setup(ax, lim)
        ax.axhline(0, color="#bbbbbb", lw=0.4, zorder=0)
        ax.axvline(0, color="#bbbbbb", lw=0.4, zorder=0)
        ax.set_title(t, fontsize=7, pad=2)
    axs[0].plot(q.x, q.y, color=SOGAN_DARK, lw=1.2)
    axs[1].plot(upper.x, upper.y, color=SOGAN_DARK, lw=1.2)
    axs[1].plot(q.x, q.y, color=SOGAN_MID, lw=2.2, alpha=0.35)
    draw_poly(axs[2], full, lw=1.0)
    save(fig, f"{OUT}/fig1_seed_to_petal.png")


def fig_flower():
    p = petal_from_quarter(quarter_arc(A, B, M))
    petals = flower(p)
    fig, axs = plt.subplots(1, 4, figsize=(3.45, 0.95))
    lim = (-1.0, 1.0, -1.0, 1.0)
    for k, ax in enumerate(axs):
        setup(ax, lim)
        ax.add_patch(Circle((0, 0), 0.012, color=SOGAN_DARK))
        for j in range(k + 1):
            draw_poly(ax, petals[j], lw=0.7, face=CREAM if j < k else "#d9b77e")
        ax.set_title(f"$k={k}$", fontsize=7, pad=1)
    save(fig, f"{OUT}/fig2_flower_rotations.png")


def fig_field(a=A, b=B, nx=7, ny=7, tilt=np.pi / 4, path=f"{OUT}/fig3_kawung_field.png", size=3.3):
    petals = build_pattern(a, b, M, nx, ny, tilt=tilt)
    fig, ax = plt.subplots(figsize=(size, size))
    c = rotate(MV.vector((nx - 1) / 2, (ny - 1) / 2), tilt)
    r = 2.2
    setup(ax, (float(c.x) - r, float(c.x) + r, float(c.y) - r, float(c.y) + r), bg=SOGAN_DARK)
    for p in petals:
        draw_poly(ax, p, face=CREAM, edge=SOGAN_MID, lw=0.35)
    for i in range(nx):
        for j in range(ny):
            c0 = rotate(MV.vector(float(i), float(j)), tilt)
            ax.add_patch(Circle((float(c0.x), float(c0.y)), 0.06, facecolor=CREAM, edgecolor=SOGAN_MID, lw=0.5, zorder=3))
    save(fig, path)


def probe_motif():
    xs = np.array([0.55, 0.95, 0.95, 0.75, 0.75, 0.62, 0.62, 0.55])
    ys = np.array([0.12, 0.12, 0.22, 0.22, 0.30, 0.30, 0.20, 0.20])
    return MV.vector(xs, ys)


def fig_d4():
    from kawung import dihedral_d4
    m1, m2 = unit(0.0), unit(np.pi / 4)
    labels = {"": "id", "a": "$m_1$", "b": "$m_2$", "ab": "$m_2m_1$", "ba": "$m_1m_2$",
              "aba": "$m_1m_2m_1$", "bab": "$m_2m_1m_2$", "abab": "$(m_2m_1)^2$"}
    p0 = probe_motif()
    fig, ax = plt.subplots(figsize=(3.3, 3.3))
    setup(ax, (-1.15, 1.15, -1.15, 1.15))
    for ang in (0, 45):
        t = np.deg2rad(ang)
        ax.plot([-1.1 * np.cos(t), 1.1 * np.cos(t)], [-1.1 * np.sin(t), 1.1 * np.sin(t)], ls="--", color=SOGAN_MID, lw=0.8)
    ax.text(1.12, -0.07, "$m_1$", fontsize=8, ha="right")
    ax.text(0.80, 0.86, "$m_2$", fontsize=8)
    for w in dihedral_d4():
        q = p0
        for ch in w:
            q = reflect(q, m1 if ch == "a" else m2)
        rotation = signed_area(q) > 0
        draw_poly(ax, q, face=CREAM if rotation else "#c9a46a", edge=SOGAN_DARK, lw=0.7)
        cx, cy = float(np.mean(q.x)), float(np.mean(q.y))
        r = np.hypot(cx, cy)
        ax.text(cx * 1.45, cy * 1.45, labels[w], fontsize=6.5, ha="center", va="center")
    ax.plot([0], [0], marker="s", color=SOGAN_DARK, ms=3)
    save(fig, f"{OUT}/fig4_d4_orbit.png")


def fig_symmetry():
    petals = build_pattern(A, B, M, 6, 6, tilt=0.0)
    fig, ax = plt.subplots(figsize=(3.3, 3.3))
    setup(ax, (0.75, 3.25, 0.75, 3.25), bg="#f7f1e3")
    for p in petals:
        draw_poly(ax, p, face=CREAM, edge=SOGAN_MID, lw=0.5)
    lc = "#1f5f8b"
    for k in np.arange(0, 4.01, 0.5):
        ax.axvline(k, color=lc, lw=0.5, alpha=0.8, zorder=4)
        ax.axhline(k, color=lc, lw=0.5, alpha=0.8, zorder=4)
    for k in range(-4, 8):
        xs = np.array([0, 5.0])
        ax.plot(xs, xs + k, color=lc, lw=0.5, ls=(0, (3, 2)), alpha=0.8, zorder=4)
        ax.plot(xs, -xs + k, color=lc, lw=0.5, ls=(0, (3, 2)), alpha=0.8, zorder=4)
    for i in range(0, 5):
        for j in range(0, 5):
            ax.plot(i, j, marker="s", color="#b3261e", ms=4.5, zorder=6)
            ax.plot(i + 0.5, j + 0.5, marker="s", color="#b3261e", ms=4.5, mfc="white", zorder=6)
            ax.plot(i + 0.5, j, marker="D", color="#2e7d32", ms=3.2, zorder=6)
            ax.plot(i, j + 0.5, marker="D", color="#2e7d32", ms=3.2, zorder=6)
    save(fig, f"{OUT}/fig5_symmetry_elements.png")


def fig_numbers():
    R = json.load(open("../results.json"))
    rows = R["E2"]["rows"]
    N = np.array([r["N"] for r in rows]); d = np.array([r["deficit"] for r in rows])
    e5 = R["E5"]["rows"]
    P = np.array([r["petals"] for r in e5]); t1 = np.array([r["median_ms"] for r in e5]); t2 = np.array([r["median_ms_sandwich"] for r in e5])
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.75))
    ax = axs[0]
    ax.loglog(N, d, "o", color=SOGAN_DARK, ms=3, label="measured")
    nn = np.logspace(np.log10(12), np.log10(700), 50)
    ax.loglog(nn, 2 * np.pi**2 / (3 * nn**2), "-", color=SOGAN_MID, lw=0.8, label=r"$2\pi^2/(3N^2)$")
    ax.set_xlabel("Number of vertices $N$", fontsize=7); ax.set_ylabel("Relative area deficit", fontsize=7)
    ax.set_title("(a)", fontsize=7); ax.tick_params(labelsize=6); ax.legend(fontsize=5.5, frameon=False)
    ax = axs[1]
    ax.loglog(P, t1, "o-", color=SOGAN_DARK, ms=3, lw=0.8, label=r"$\mathbf{v}e^{I\theta}$")
    ax.loglog(P, t2, "s--", color=SOGAN_MID, ms=3, lw=0.8, label=r"$R\mathbf{v}\tilde{R}$")
    ax.set_xlabel("Number of petals", fontsize=7); ax.set_ylabel("Build time (ms)", fontsize=7)
    ax.set_title("(b)", fontsize=7); ax.tick_params(labelsize=6); ax.legend(fontsize=5.5, frameon=False)
    fig.tight_layout(pad=0.3)
    save(fig, f"{OUT}/fig6_area_runtime.png")


def fig_variants():
    W = 6.0
    fig, axs = plt.subplots(1, 3, figsize=(3.45, 1.25))
    for ax, (name, s, dots) in zip(axs, (("Picis", 1.0, 0), ("Sen", 1.6, 2), ("Beton", 2.5, 0))):
        n = int(np.ceil(1.5 * W / s)) + 3
        petals = build_pattern(A * s, B * s, M, n, n, s, tilt=np.pi / 4)
        c = rotate(MV.vector((n - 1) * s / 2, (n - 1) * s / 2), np.pi / 4)
        cx, cy = float(c.x), float(c.y)
        setup(ax, (cx - W / 2, cx + W / 2, cy - W / 2, cy + W / 2), bg=SOGAN_DARK)
        for p in petals:
            draw_poly(ax, p, face=CREAM, edge=SOGAN_MID, lw=0.4)
        if dots:
            base = MV.vector(np.array([A * s / 3]), np.array([0.0]))
            pair = [base, reflect(base, unit(np.pi / 2))]
            for i in range(n):
                for j in range(n):
                    for k in (0, 1):
                        for d0 in pair:
                            q = rotate(translate(rotate(translate(d0, (s / 2, 0)), k * np.pi / 2), (i * s, j * s)), np.pi / 4)
                            ax.add_patch(Circle((float(q.x[0]), float(q.y[0])), 0.06 * s, color=SOGAN_DARK, zorder=4))
        ax.set_title(name, fontsize=7, pad=2)
    save(fig, f"{OUT}/fig7_variants.png")


if __name__ == "__main__":
    fig_seed_to_petal(); fig_flower(); fig_field()
    fig_d4(); fig_symmetry(); fig_numbers(); fig_variants()
