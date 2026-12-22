import json
import platform
import time
import numpy as np
from scipy.spatial import cKDTree

import ga2d
from ga2d import MV, unit, rotate, rotate_sandwich, reflect, translate, signed_area, exp_I
from kawung import petal, flower, build_pattern, dihedral_d4, quarter_arc, petal_from_quarter

A, B, M, S = 0.42, 0.24, 32, 1.0
rng = np.random.default_rng(2123)
R = {}


def maxabs(*pairs):
    return float(max(np.max(np.abs(p - q)) for p, q in pairs))


def e1_rotation():
    pts = rng.uniform(-1, 1, size=(100_000, 2))
    v = MV.vector(pts[:, 0], pts[:, 1])
    angles = np.concatenate([np.deg2rad(np.arange(360)), rng.uniform(0, 2 * np.pi, 1000)])
    e_mat = e_sand = e_cplx = 0.0
    for th in angles:
        g = rotate(v, th)
        c, s = np.cos(th), np.sin(th)
        mx, my = c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1]
        sw = rotate_sandwich(v, th)
        z = (pts[:, 0] + 1j * pts[:, 1]) * np.exp(1j * th)
        e_mat = max(e_mat, maxabs((g.x, mx), (g.y, my)))
        e_sand = max(e_sand, maxabs((sw.x, g.x), (sw.y, g.y)), float(np.max(np.abs(sw.s))), float(np.max(np.abs(sw.b))))
        e_cplx = max(e_cplx, maxabs((g.x, z.real), (g.y, z.imag)))
    R["E1"] = {"points": len(pts), "angles": len(angles), "max_err_matrix": e_mat,
               "max_err_sandwich": e_sand, "max_err_complex": e_cplx}


def e2_area():
    rows = []
    for m in (4, 8, 16, 32, 64, 128):
        p = petal(A, B, m)
        n = len(p.x)
        a_ga = float(signed_area(p))
        a_n = n / 2 * A * B * np.sin(2 * np.pi / n)
        rows.append({"M": m, "N": n, "A_GA": a_ga, "A_N": a_n, "abs_diff": abs(a_ga - a_n),
                     "deficit": 1 - a_ga / (np.pi * A * B), "approx_deficit": 2 * np.pi**2 / (3 * n**2)})
    p = petal(A, B, M)
    a0 = float(signed_area(p))
    rot_err = refl_err = 0.0
    for _ in range(100):
        th = rng.uniform(0, 2 * np.pi)
        rot_err = max(rot_err, abs(float(signed_area(rotate(p, th))) - a0))
        refl_err = max(refl_err, abs(float(signed_area(reflect(p, unit(rng.uniform(0, np.pi))))) + a0))
    R["E2"] = {"rows": rows, "pi_ab": float(np.pi * A * B), "A_M32": a0,
               "max_rot_area_err": rot_err, "max_refl_area_err": refl_err, "trials": 100}


def e3_double_reflection():
    pts = rng.uniform(-1, 1, size=(10_000, 2))
    v = MV.vector(pts[:, 0], pts[:, 1])
    out = []
    for deg in (15, 22.5, 30, 36, 45, 60, 90):
        al = np.deg2rad(deg)
        u1, u2 = unit(0.0), unit(al)
        dbl = reflect(reflect(v, u1), u2)
        rot = rotate(v, 2 * al)
        R_ = u2 * u1
        target = exp_I(-al)
        out.append({"alpha_deg": deg, "max_err": maxabs((dbl.x, rot.x), (dbl.y, rot.y)),
                    "rotor_err": maxabs((R_.s, target.s), (R_.b, target.b), (R_.x, 0), (R_.y, 0)),
                    "u2u1": [float(R_.s), float(R_.b)]})
    R["E3"] = {"points": len(pts), "rows": out, "max_err": max(r["max_err"] for r in out)}


def classify(word):
    m1, m2 = unit(0.0), unit(np.pi / 4)
    tri = MV.vector(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    img = tri
    for ch in word:
        img = reflect(img, m1 if ch == "a" else m2)
    area = float(signed_area(img))
    if area > 0:
        ang = np.degrees(np.arctan2(float(img.y[1]), float(img.x[1]))) % 360
        return f"rotation {round(ang) % 360} deg", area
    ang = (np.degrees(np.arctan2(float(img.y[1]), float(img.x[1]))) / 2) % 180
    return f"mirror at {round(ang) % 180} deg", area


def apply_word(p, word):
    m1, m2 = unit(0.0), unit(np.pi / 4)
    for ch in word:
        p = reflect(p, m1 if ch == "a" else m2)
    return p


def cloud(petals):
    return np.concatenate([p.xy() for p in petals])


def e4_symmetry():
    words = dihedral_d4()
    fl = flower(petal(A, B, M), S)
    base = cloud(fl)
    tree = cKDTree(base)
    rows = []
    for w in words:
        img = cloud([apply_word(p, w) for p in fl])
        d = float(np.max(tree.query(img)[0]))
        kind, area = classify(w)
        rows.append({"word": w or "identity", "type": kind, "triangle_area_sign": int(np.sign(area)), "max_dist": d})

    field = build_pattern(A, B, M, 9, 9, S, tilt=0.0)
    pts = cloud(field)
    ftree = cKDTree(pts)

    def about(c, f):
        def g(p):
            q = translate(p, (-c[0], -c[1]))
            q = f(q)
            return translate(q, c)
        return g

    ops = {
        "rot90_node(4,4)": about((4, 4), lambda q: rotate(q, np.pi / 2)),
        "rot90_cell(4.5,4.5)": about((4.5, 4.5), lambda q: rotate(q, np.pi / 2)),
        "rot180_petal(4.5,4)": about((4.5, 4), lambda q: rotate(q, np.pi)),
        "mirror_x=4": about((4, 4), lambda q: reflect(q, unit(np.pi / 2))),
        "mirror_y=4": about((4, 4), lambda q: reflect(q, unit(0.0))),
        "mirror_x=4.5": about((4.5, 4), lambda q: reflect(q, unit(np.pi / 2))),
        "mirror_y=x": about((4, 4), lambda q: reflect(q, unit(np.pi / 4))),
        "translate(1,0)": lambda q: translate(q, (1, 0)),
        "translate(0,1)": lambda q: translate(q, (0, 1)),
        "CONTROL_rot45_node": about((4, 4), lambda q: rotate(q, np.pi / 4)),
        "CONTROL_translate(0.5,0)": lambda q: translate(q, (0.5, 0)),
    }
    frows = []
    v = MV.vector(pts[:, 0], pts[:, 1])
    for name, f in ops.items():
        img = f(v).xy()
        keep = np.all((img >= 2) & (img <= 6), axis=1)
        d = float(np.max(ftree.query(img[keep])[0]))
        frows.append({"op": name, "points_checked": int(keep.sum()), "max_dist": d})
    R["E4"] = {"group_order": len(words), "flower": rows, "field": frows,
               "max_flower_dist": max(r["max_dist"] for r in rows),
               "max_field_dist": max(r["max_dist"] for r in frows if not r["op"].startswith("CONTROL")),
               "min_control_dist": min(r["max_dist"] for r in frows if r["op"].startswith("CONTROL"))}


def build_pattern_sandwich(a, b, m, nx, ny, spacing=1.0, tilt=np.pi / 4):
    unit_flower = flower(petal(a, b, m), spacing)
    out = []
    for i in range(nx):
        for j in range(ny):
            for k in (0, 1):
                out.append(rotate_sandwich(translate(unit_flower[k], (i * spacing, j * spacing)), tilt))
    return out


def e5_cost():
    rows = []
    for n in (4, 8, 16, 32, 64, 128):
        ga2d.COUNTER.update(on=True, n=0)
        build_pattern(A, B, M, n, n, S)
        counted = ga2d.COUNTER["n"]
        ga2d.COUNTER.update(n=0)
        build_pattern_sandwich(A, B, M, n, n, S)
        counted_sw = ga2d.COUNTER["n"]
        ga2d.COUNTER.update(on=False, n=0)
        reps = 7 if n <= 32 else 3
        t, ts = [], []
        for _ in range(reps):
            t0 = time.perf_counter(); build_pattern(A, B, M, n, n, S); t.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); build_pattern_sandwich(A, B, M, n, n, S); ts.append(time.perf_counter() - t0)
        petals = 2 * n * n
        rows.append({"n": n, "petals": petals, "products": counted, "formula": 22 * M + 4 + 8 * M * n * n,
                     "products_sandwich": counted_sw, "median_ms": 1e3 * float(np.median(t)),
                     "median_ms_sandwich": 1e3 * float(np.median(ts)), "reps": reps,
                     "us_per_petal": 1e6 * float(np.median(t)) / petals})
    R["E5"] = {"rows": rows}


def e6_variants():
    out = {}
    for name, s in (("Picis", 1.0), ("Sen", 1.6), ("Beton", 2.5)):
        W = 40.0
        n = int(np.ceil(W / s)) + 2
        a, b = A * s, B * s
        petals = build_pattern(a, b, M, n, n, s, tilt=0.0)
        centers = np.array([[float(np.mean(p.x)), float(np.mean(p.y))] for p in petals])
        inside = np.sum(np.all((centers >= 0) & (centers < W), axis=1))
        out[name] = {"spacing": s, "a": a, "b": b, "petal_centres_in_window": int(inside),
                     "expected_2W2_over_s2": 2 * W * W / s**2, "coverage": 2 * np.pi * a * b / s**2}
    a = A
    sweep = []
    for b in (0.16, 0.20, 0.24, 0.26, float(np.sqrt(0.25 - 0.42**2)), 0.28, 0.30):
        r = np.hypot(a, b)
        sweep.append({"b": b, "a_over_b": a / b, "sqrt_a2b2": r, "gap": np.sqrt(2) * (0.5 - r),
                      "overlap": bool(r > 0.5), "coverage": 2 * np.pi * a * b})
    R["E6"] = {"variants": out, "sweep_a042": sweep, "overlap_threshold_b": float(np.sqrt(0.25 - A**2)),
               "max_coverage_circle": float(np.pi / 4), "window_W": 40.0}


def overlap_check():
    p = petal(A, B, 256)
    h = translate(p, (0.5, 0))
    v = rotate(h, np.pi / 2)
    d = float(np.min(cKDTree(h.xy()).query(v.xy())[0]))
    R["gap_numeric"] = {"min_vertex_distance_h_v": d, "formula": float(np.sqrt(2) * (0.5 - np.hypot(A, B))),
                        "node_gap": 2 * (0.5 - A), "coverage": 2 * np.pi * A * B}


if __name__ == "__main__":
    R["params"] = {"a": A, "b": B, "M": M, "s": S, "seed": 2123}
    R["machine"] = {"python": platform.python_version(), "numpy": np.__version__,
                    "cpu": "Intel Xeon @ 2.10 GHz (2 vCPU)", "os": platform.system()}
    e1_rotation(); print("E1", R["E1"])
    e2_area(); print("E2 done")
    e3_double_reflection(); print("E3", R["E3"]["max_err"])
    e4_symmetry(); print("E4", R["E4"]["max_flower_dist"], R["E4"]["max_field_dist"], R["E4"]["min_control_dist"])
    e5_cost(); print("E5 done")
    e6_variants(); overlap_check()
    with open("../results.json", "w") as f:
        json.dump(R, f, indent=2, default=float)
    print(json.dumps({k: R[k] for k in ("E2", "E4", "E5", "E6", "gap_numeric")}, indent=1, default=float)[:6000])
