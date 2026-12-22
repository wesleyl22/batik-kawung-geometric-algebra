import numpy as np
from ga2d import MV, unit, rotate, reflect, translate, exp_I

E1_AXIS = unit(0.0)
E2_AXIS = unit(np.pi / 2)


def quarter_arc(a, b, m):
    t = np.linspace(0.0, np.pi / 2, m + 1)
    return MV.vector(a * np.cos(t), b * np.sin(t))


def concat(*parts):
    return MV.vector(np.concatenate([p.x for p in parts]), np.concatenate([p.y for p in parts]))


def flip(p):
    return MV.vector(p.x[::-1], p.y[::-1])


def petal_from_quarter(q):
    """Closed CCW outline from a quarter arc (t: 0..pi/2) using two mirrors."""
    q2 = flip(reflect(q, E2_AXIS))
    upper = concat(q, MV.vector(q2.x[1:], q2.y[1:]))
    lower = flip(reflect(upper, E1_AXIS))
    return MV.vector(np.concatenate([upper.x, lower.x[1:-1]]),
                     np.concatenate([upper.y, lower.y[1:-1]]))


def petal(a, b, m):
    return petal_from_quarter(quarter_arc(a, b, m))


def flower(p_origin, spacing=1.0):
    """Four petals around the origin: petal moved to (spacing/2, 0) then rotated by k*pi/2."""
    base = translate(p_origin, (spacing / 2.0, 0.0))
    return [rotate(base, k * np.pi / 2) for k in range(4)]


def lattice_offsets(nx, ny, spacing=1.0):
    return [(i * spacing, j * spacing) for i in range(nx) for j in range(ny)]


def build_pattern(a, b, m, nx, ny, spacing=1.0, tilt=np.pi / 4):
    """All petals of an nx-by-ny kawung field, rotated by `tilt` (rad) with a rotor."""
    unit_flower = flower(petal(a, b, m), spacing)
    petals = []
    for (tx, ty) in lattice_offsets(nx, ny, spacing):
        for k in (0, 1):
            petals.append(rotate(translate(unit_flower[k], (tx, ty)), tilt))
    return petals


def dihedral_d4():
    """Compose the two generating mirrors (e1 and the 45-degree line) into the D4 group."""
    m1, m2 = unit(0.0), unit(np.pi / 4)
    probe = MV.vector(1.0, 0.3)
    words = {"": probe}
    frontier = [""]
    while frontier:
        nxt = []
        for w in frontier:
            for name, u in (("a", m1), ("b", m2)):
                img = reflect(words[w], u)
                key = (round(float(img.x), 9), round(float(img.y), 9))
                if all((round(float(v.x), 9), round(float(v.y), 9)) != key for v in words.values()):
                    words[w + name] = img
                    nxt.append(w + name)
        frontier = nxt
    return words
