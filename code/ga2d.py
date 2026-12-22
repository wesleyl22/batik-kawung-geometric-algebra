import numpy as np

COUNTER = {"on": False, "n": 0}


class MV:
    """Multivector of G(2,0): s + x e1 + y e2 + b e12. Components may be arrays."""

    __slots__ = ("s", "x", "y", "b")

    def __init__(self, s=0.0, x=0.0, y=0.0, b=0.0):
        self.s = np.asarray(s, dtype=float)
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.b = np.asarray(b, dtype=float)

    @staticmethod
    def vector(x, y):
        return MV(0.0, x, y, 0.0)

    @staticmethod
    def scalar(s):
        return MV(s, 0.0, 0.0, 0.0)

    def __add__(self, o):
        o = o if isinstance(o, MV) else MV.scalar(o)
        return MV(self.s + o.s, self.x + o.x, self.y + o.y, self.b + o.b)

    def __sub__(self, o):
        o = o if isinstance(o, MV) else MV.scalar(o)
        return MV(self.s - o.s, self.x - o.x, self.y - o.y, self.b - o.b)

    def __neg__(self):
        return MV(-self.s, -self.x, -self.y, -self.b)

    def __mul__(self, o):
        if not isinstance(o, MV):
            return MV(self.s * o, self.x * o, self.y * o, self.b * o)
        a0, a1, a2, a3 = self.s, self.x, self.y, self.b
        b0, b1, b2, b3 = o.s, o.x, o.y, o.b
        if COUNTER["on"]:
            COUNTER["n"] += int(np.broadcast(a0, a1, a2, a3, b0, b1, b2, b3).size)
        return MV(
            a0 * b0 + a1 * b1 + a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 - a2 * b3 + a3 * b2,
            a0 * b2 + a2 * b0 + a1 * b3 - a3 * b1,
            a0 * b3 + a3 * b0 + a1 * b2 - a2 * b1,
        )

    __rmul__ = lambda self, o: self * o

    def reverse(self):
        return MV(self.s, self.x, self.y, -self.b)

    def inner(self, o):
        return self.x * o.x + self.y * o.y

    def outer(self, o):
        return self.x * o.y - self.y * o.x

    def norm2(self):
        return self.s**2 + self.x**2 + self.y**2 + self.b**2

    def inverse_vector(self):
        n2 = self.x**2 + self.y**2
        return MV(0.0, self.x / n2, self.y / n2, 0.0)

    def xy(self):
        return np.stack([np.broadcast_to(self.x, np.broadcast(self.x, self.y).shape),
                         np.broadcast_to(self.y, np.broadcast(self.x, self.y).shape)], axis=-1)

    def __repr__(self):
        return f"MV(s={self.s}, e1={self.x}, e2={self.y}, e12={self.b})"


I = MV(0.0, 0.0, 0.0, 1.0)
e1 = MV.vector(1.0, 0.0)
e2 = MV.vector(0.0, 1.0)


def exp_I(theta):
    return MV(np.cos(theta), 0.0, 0.0, np.sin(theta))


def rotate(v, theta):
    return v * exp_I(theta)


def rotor(theta):
    return exp_I(-theta / 2.0)


def rotate_sandwich(v, theta):
    R = rotor(theta)
    return R * v * R.reverse()


def unit(angle):
    return MV.vector(np.cos(angle), np.sin(angle))


def reflect(v, u):
    return u * v * u.inverse_vector()


def translate(v, t):
    return MV.vector(v.x + t[0], v.y + t[1])


def signed_area(poly):
    p = poly
    q = MV.vector(np.roll(p.x, -1), np.roll(p.y, -1))
    return 0.5 * np.sum(p.outer(q))


def from_xy(arr):
    arr = np.asarray(arr, dtype=float)
    return MV.vector(arr[..., 0], arr[..., 1])
