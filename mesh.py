"""Procedural meshes. Coordinates are right, forward, up in metres."""

import numpy as np
from scipy.interpolate import PchipInterpolator


def color(c):
    if isinstance(c, str):
        return np.array(list(bytes.fromhex(c))) / 255.0
    return np.asarray(c)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-9)


class Mesh:
    def __init__(self):
        self.parts = []

    def data(self):
        return np.concatenate(self.parts).reshape(-1, 10).astype("f")

    def surface(self, p, c, mat=0, n=None):
        p = np.array(p, dtype=float)
        if n is None:
            n = unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
        v = np.empty((*p.shape[:2], 10), dtype="f")
        v[:, :, :3] = p
        v[:, :, 3:6] = n
        v[:, :, 6:9] = color(c)
        v[:, :, 9] = mat
        q = np.stack([v[:-1, :-1], v[1:, :-1], v[1:, 1:], v[:-1, 1:]], axis=2)
        self.parts.append(q[:, :, [0, 1, 2, 0, 2, 3]].reshape(-1, 10))

    def block(self, center, size, c, mat=0):
        p = np.array(center)
        s = np.array(size) * 0.5
        for axis in range(3):
            for k in (-1, 1):
                u, v, w = np.roll(np.eye(3), axis, axis=0)
                self.surface(
                    [
                        [p + s * (k * u + a * v + b * w) for b in (-1, 1)]
                        for a in (-1, 1)
                    ],
                    c,
                    mat,
                    k * u,
                )

    def tube(self, path, r, c, mat=0, N=10):
        path = np.array(path)
        tangent = unit(np.gradient(path, axis=0))
        a = unit(np.cross(tangent, np.eye(3)[np.argmin(abs(tangent[0]))]))
        b = np.cross(tangent, a)
        phi = np.linspace(0, np.pi * 2, N + 1)[:, None]
        normal = np.cos(phi) * a[:, None, :] + np.sin(phi) * b[:, None, :]
        self.surface(
            path[:, None, :] + normal * np.asarray(r)[..., None, None], c, mat, normal
        )

    def oval(self, p, r, c, mat=0, N=20):
        a, b = np.meshgrid(
            np.linspace(0, np.pi * 2, N + 1),
            np.linspace(-np.pi / 2, np.pi / 2, N // 2 + 1),
        )
        n = np.stack((np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)), axis=-1)
        self.surface(p + n * r, c, mat, unit(n / r))

    def shadow(self, w, l):
        xy = np.array([[[-w, -l], [w, -l]], [[-w, l], [w, l]]])
        self.surface(
            np.dstack((xy, np.full((2, 2), 0.14))),
            "000000",
            4,
            np.dstack((xy / [w, l], np.ones((2, 2)))),
        )


def car(kind="ego", brake=False):
    m = Mesh()
    ego = kind == "ego"
    sport = kind in ("sedan", "ego")
    pickup = kind == "pickup"
    truck = kind in ("truck", "bus")
    body = "ae1022" if ego else "b4b5b7"
    glass = "101116" if ego else "85868a"
    rubber = "1e1d22" if ego else "494b50"
    trim = "261e24" if ego else "8c8e92"
    recess = "680c1a" if ego else "888a8e"
    lamp = "ff2e30" if brake else "9d0015" if ego else "949598"
    if not truck:
        m.shadow(1.56, 3.0)
    # Lower body loft, sculpted rear deck, haunches and wraparound bumpers.
    knots = [
        -2.35,
        -2.31,
        -2.24,
        -2.13,
        -1.96,
        -1.63,
        -1.38,
        -0.9,
        -0.3,
        0.5,
        1.1,
        1.45,
        1.86,
        2.07,
        2.25,
        2.33,
        2.35,
    ]
    widths = [
        0.54,
        0.70,
        0.81,
        0.89,
        0.924,
        0.947,
        0.947,
        0.922,
        0.917,
        0.916,
        0.935,
        0.94,
        0.90,
        0.83,
        0.70,
        0.53,
        0.35,
    ]
    z = [
        0.59,
        0.81,
        0.945,
        0.977,
        0.985,
        0.98,
        0.954,
        0.925,
        0.91,
        0.884,
        0.87,
        0.849,
        0.784,
        0.723,
        0.645,
        0.57,
        0.51,
    ]
    if not sport:
        z = np.array(z) + 0.14
    ys = np.unique(np.r_[np.linspace(-2.35, 2.35, 78), knots])
    Y = np.array(ys)
    w = PchipInterpolator(knots, widths)(Y)
    z = PchipInterpolator(knots, z)(Y)
    for k in (-1, 1):
        a = np.array(
            [
                0.0,
                0.48,
                0.73,
                0.84,
                0.923,
                0.975,
                1,
                1.002,
                0.984,
                0.976,
                0.99,
                0.95,
                0.80,
                0,
            ]
        )
        b = np.array(
            [
                0.0,
                0.007,
                0.024,
                0.038,
                0.056,
                0.086,
                0.145,
                0.18,
                0.208,
                0.39,
                0.53,
                0.65,
                0.706,
                0.706,
            ]
        )
        pts = np.stack(
            np.broadcast_arrays(
                k * w[:, None] * a,
                Y[:, None],
                np.maximum(0.153, z[:, None] - b * (z[:, None] - 0.153) / 0.706),
            ),
            axis=-1,
        )
        m.surface(pts, body, 1)
        m.tube(np.c_[k * w * 0.967, Y, z * 0.0 + 0.183], 0.038, rubber)
        m.tube(np.c_[k * w * 1.001, Y, z - 0.168], 0.006, recess)
    # Continuous greenhouse with a glass roof, rear window and front windshield.
    if sport:
        sy = [-1.99, -1.78, -1.46, -1.08, -0.68, -0.28, 0.12, 0.42, 0.68, 0.94, 1.25]
        sz = [
            0.971,
            1.012,
            1.119,
            1.275,
            1.387,
            1.433,
            1.426,
            1.383,
            1.28,
            1.116,
            0.854,
        ]
        sw = [0.71, 0.75, 0.788, 0.803, 0.802, 0.799, 0.795, 0.788, 0.771, 0.752, 0.724]
    else:
        sy = [-2.18, -2.07, -1.91, -1.78, -1.47, -0.75, -0.32, 0.16, 0.5, 0.83, 1.21]
        sz = [1.06, 1.43, 1.66, 1.737, 1.775, 1.794, 1.798, 1.778, 1.643, 1.34, 1.0]
        sw = [0.78, 0.795, 0.793, 0.796, 0.79, 0.798, 0.802, 0.802, 0.8, 0.78, 0.762]
        if pickup:
            sy[:5] = [-0.98, -0.965, -0.94, -0.85, -0.8]
            m.block((0, -1.58, 1.12), (1.62, 1.09, 0.04), trim)
    fh = PchipInterpolator(sy, sz)
    fw = PchipInterpolator(sy, sw)

    def canopy(y, u):
        top = fh(y)
        side = fw(y)
        sill = np.interp(y, [-2, 1.25], [0.963, 0.84]) + (0 if sport else 0.14)
        rise = np.maximum(0, top - sill)
        side = side * (1 - 0.125 * np.abs((y + 0.26) / 1.62) ** 3) if sport else side
        return np.stack(
            np.broadcast_arrays(
                u * side,
                y,
                top - (0.037 * u**2 + 0.055 * u**8) * np.minimum(1, rise / 0.18),
            ),
            axis=-1,
        )

    for a, b, c in (
        [
            (sy[0], -1.66, body),
            (-1.66, -0.39, glass),
            (-0.39, -0.368, trim),
            (-0.368, 0.44, glass),
            (0.44, 0.47, trim),
            (0.47, sy[-1], glass),
        ]
        if sport
        else [(sy[0], sy[2], glass), (sy[2], 0.32, body), (0.32, sy[-1], glass)]
    ):
        y = np.linspace(a, b, 25)[:, None]
        m.surface(canopy(y, np.linspace(-0.907, 0.907, 33)), c, 2 if c == glass else 1)
    for k in [-1, 1]:
        y = np.linspace(sy[0], sy[-1], 86)
        m.surface(canopy(y[:, None], k * np.linspace(0.907, 1, 6)), body, 1)
        top = canopy(y, k)
        bot = np.c_[
            k * np.interp(y, [-2, -1, 0.55, 1.25], [0.81, 0.871, 0.862, 0.804]),
            y,
            np.interp(y, [-2, 1.25], [0.95, 0.844]) + (0 if sport else 0.14),
        ]
        u = np.linspace(0, 1, 6)[None, :, None]
        side = top[:, None, :] * (1 - u) + bot[:, None, :] * u
        side[:, :, 0] += k * 0.016 * np.sin(np.pi * u[:, :, 0])
        m.surface(side, glass, 2)
        m.tube(top, 0.035, body, 1)
        m.tube(bot, 0.017, trim)
        for yy in [sy[0] + 0.16, -0.19, 1.04]:
            j = np.argmin(abs(yy - y))
            m.tube(side[j], 0.032, trim)
        for yy in (-0.84, 0.32):
            m.tube([(k * 0.935, yy, 0.816), (k * 0.939, yy + 0.16, 0.815)], 0.016, trim)
        m.tube([(k * 0.81, 0.78, 0.92), (k * 1.018, 0.76, 0.985)], 0.028, trim)
        m.oval((k * 1.003, 0.76, 1.007), (0.109, 0.085, 0.056), body, 1)
        m.oval((k * 1.003, 0.701, 1.005), (0.086, 0.021, 0.041), trim, 2)
        # Tires, rounded arches and turbine spokes.
        for yy in [-1.446, 1.433]:
            R = 0.343 if sport else 0.381
            t = np.linspace(-0.48, np.pi + 0.48, 39)
            m.tube(
                np.c_[np.full_like(t, k * 0.93), yy + R * np.cos(t), R + R * np.sin(t)],
                0.031,
                rubber,
            )
            for xx, rad, col in [
                (0.944, R, rubber),
                (0.963, R * 0.767, trim),
                (0.968, R * 0.63, rubber),
                (0.981, 0.07, trim),
            ]:
                m.oval((k * xx, yy, R), (0.026, rad, rad), col, 0, 32)
            for t in np.arange(10) * np.pi / 5:
                m.tube(
                    [
                        (k * 0.983, yy + 0.05 * np.cos(t), R + 0.05 * np.sin(t)),
                        (
                            k * 0.977,
                            yy + 0.246 * np.cos(t + 0.24),
                            R + 0.246 * np.sin(t + 0.24),
                        ),
                    ],
                    0.017,
                    "62656c" if ego else "8b8d91",
                    0,
                    5,
                )
        # Wrapped tail lamp with a recessed centre.
        dz = 0 if sport else 0.14
        pts = np.array(
            [
                [0.351, -2.321, 0.818],
                [0.56, -2.32, 0.818],
                [0.724, -2.303, 0.82],
                [0.831, -2.229, 0.826],
                [0.902, -2.104, 0.84],
                [0.932, -1.91, 0.871],
                [0.946, -1.82, 0.877],
            ]
        )
        pts[:, 0] *= k
        pts[:, 2] += dz
        m.tube(pts, 0.062, trim)
        if brake:
            m.tube(pts + [0.013 * k, -0.041, 0.018], 0.045, "ff3030", 3)
        m.tube(pts + [0.009 * k, -0.023, 0.017], 0.038, lamp, 3)
        m.tube(
            pts[:4] + [0.008 * k, -0.026, -0.029], 0.016, "ff494a" if ego else lamp, 3
        )
        m.tube(
            [
                (k * 0.52, 2.317, 0.538 + dz),
                (k * 0.26, 2.356, 0.54 + dz),
                (0, 2.36, 0.54 + dz),
            ],
            0.03,
            trim,
        )
        m.tube(
            [(k * 0.7, 2.265, 0.318), (k * 0.38, 2.352, 0.316), (0, 2.366, 0.305)],
            0.057,
            rubber,
        )
        m.tube(
            [
                (k * 0.89, 1.78, 0.715 + dz),
                (k * 0.825, 2.05, 0.666 + dz),
                (k * 0.53, 2.304, 0.578 + dz),
            ],
            0.044,
            "e4e8eb",
            3,
        )
    m.block((0, -2.343, 0.33), (1.29, 0.065, 0.14), rubber)
    m.block((0, -2.349, 0.534), (0.5, 0.028, 0.188), recess)
    m.block((0, -2.367, 0.54), (0.399, 0.014, 0.13), "282731" if ego else "999b9e")
    if ego:
        m.tube(
            [(-0.665, -2.242, 0.952), (0, -2.252, 0.98), (0.665, -2.242, 0.952)],
            0.025,
            "301e24",
        )
        letters = [
            "111010010010010",
            "111100110100111",
            "111100111001111",
            "100100100100111",
            "010101111101101",
        ]
        for j, s in enumerate(letters):
            for i, a in enumerate(s):
                if a == "1":
                    m.block(
                        (
                            (j - 2) * 0.114 + (i % 3 - 1) * 0.017,
                            -2.341,
                            0.808 - i // 3 * 0.012,
                        ),
                        (0.017, 0.015, 0.012),
                        "ebd9dc",
                        3,
                    )
        if brake:
            m.tube(
                [(-0.38, -1.624, 1.096), (0, -1.624, 1.116), (0.38, -1.624, 1.096)],
                0.021,
                "ff3030",
                3,
            )
    if kind == "van":
        m.block((0, -0.53, 1.36), (1.948, 4.2, 1.86), "b2b4b8")
        m.block((0, 1.55, 1.47), (1.926, 1.0, 1.32), "b7b8ba")
        m.block((0, 1.65, 1.64), (1.946, 0.812, 0.554), glass, 2)
        m.block((0, -2.646, 0.473), (1.948, 0.084, 0.208), rubber)
        for k in (-1, 1):
            m.block((k * 0.456, -2.642, 1.419), (0.885, 0.03, 1.45), "a1a2a6")
            m.block((k * 0.466, -2.664, 1.42), (0.864, 0.032, 1.42), "b5b7ba")
            m.block((k * 0.902, -2.68, 1.1), (0.104, 0.03, 0.81), trim)
            m.block((k * 0.967, -0.55, 1.46), (0.031, 3.94, 1.23), trim)
            m.block((k * 0.986, -0.55, 1.46), (0.017, 3.89, 1.19), "babcbe")
            m.block((k * 0.981, 1.37, 1.61), (0.039, 0.91, 0.59), glass, 2)
            m.block((k * 0.825, -0.56, 2.35), (0.088, 3.7, 0.087), trim)
            for yy in [-1.74, 0.75]:
                m.block((0, yy, 2.402), (1.94, 0.095, 0.078), trim)
            m.oval((k * 1.003, -1.54, 0.35), (0.06, 0.369, 0.369), rubber)
    if truck:
        m.shadow(1.85, 4.6)
        m.block((0, -1.4, 0.534), (2.17, 4.3, 0.235), rubber)
        m.block((0, 1.7, 2.755), (2.04, 1.45, 0.32), "bdbfc2")
        m.block((0, 1.97, 0.84), (2.14, 1.73, 0.62), "aeb1b4")
        m.block((0, -1.04, 3.23), (2.225, 4.75, 0.033), "cdced0")
        m.block((0, -3.55, 0.39), (2.26, 0.20, 0.18), trim)
        for k in [-1, 1]:
            for wheel in (-2.46, 1.92):
                m.oval((k * 1.134, wheel, 0.405), (0.153, 0.411, 0.411), rubber)
                m.oval((k * 1.27, wheel, 0.405), (0.031, 0.249, 0.249), trim)
                m.oval((k * 1.286, wheel, 0.405), (0.025, 0.163, 0.163), "b5b5b6")
            m.block((k * 1.173, -1.065, 0.715), (0.04, 4.9, 0.052), "8a8c90")
            for yy in np.arange(-3.36, 1.4, 0.75):
                m.block((k * 1.169, yy, 1.84), (0.023, 0.028, 2.31), "adafb2")
            m.block((k * 1.142, 2.63, 1.92), (0.163, 0.164, 0.341), trim)
            m.block((k * 1.095, -3.528, 1.84), (0.065, 0.06, 2.72), trim)
            m.block((k * 0.935, -3.589, 0.574), (0.298, 0.046, 0.124), rubber)
            m.block((k * 0.58, -3.55, 1.56), (0.04, 0.056, 1.92), trim)
            m.block((k * 0.58, -3.59, 0.951), (0.262, 0.06, 0.044), rubber)
            m.block((k * 1.168, -1.10, 2.99), (0.055, 4.94, 0.064), trim)
        m.block((0, -3.55, 3.14), (2.2, 0.049, 0.06), trim)
        m.block((0, -3.55, 0.69), (2.2, 0.049, 0.09), trim)
        m.block((0, -1.05, 1.85), (2.32, 4.87, 2.73), "c1c2c4")
        m.block((0, -3.496, 1.85), (2.18, 0.02, 2.57), "a6a7a9")
        for k in (-1, 1):
            m.block((k * 0.52, -3.515, 1.85), (0.99, 0.026, 2.48), "babcbe")
            m.block((k * 0.91, -3.525, 0.63), (0.18, 0.035, 0.1), lamp)
            m.oval((k * 1.098, -2.55, 0.39), (0.093, 0.398, 0.398), rubber)
        m.block((0, 1.885, 1.45), (2.15, 1.36, 2.35), "b5b6b9")
        m.block((0, 1.9, 2.1), (2.175, 1.375, 0.73), glass, 2)
    return m.data()


def human(phase, cycle=False):
    m = Mesh()
    c = "797b80"
    m.shadow(0.43, 0.53)
    m.oval((0, 0, 1.61), (0.111, 0.117, 0.142), c)
    m.oval((0, 0, 1.202), (0.202, 0.135, 0.324), c)
    m.tube(
        [(0, 0, 0.83), (0, 0, 1.04), (0, 0, 1.36), (0, 0, 1.495)],
        [0.147, 0.153, 0.181, 0.06],
        c,
    )
    for k in (-1, 1):
        a = np.sin(phase) * k
        m.tube(
            [
                (k * 0.153, 0, 1.392),
                (k * 0.23, -0.158 * a, 1.109),
                (k * 0.22, -0.226 * a + 0.148, 0.867),
            ],
            [0.074, 0.063, 0.048],
            c,
        )
        m.oval((k * 0.22, -0.226 * a + 0.148, 0.85), (0.043, 0.051, 0.075), c)
        lift = max(0, np.cos(phase) * k) * 0.145
        leg = [
            (k * 0.09, 0, 0.885),
            (k * 0.11, 0.166 * a + lift, 0.488),
            (k * 0.112, 0.292 * a, 0.106 + lift),
        ]
        m.tube(leg, [0.098, 0.081, 0.051], c)
        m.oval((k * 0.112, 0.292 * a + 0.047, 0.071 + lift), (0.062, 0.132, 0.059), c)
        if cycle:
            t = np.linspace(0, np.pi * 2, 33)
            m.tube(
                np.c_[t * 0, 0.61 * k + 0.334 * np.cos(t), 0.35 + 0.334 * np.sin(t)],
                0.035,
                c,
            )
            m.tube([(0, k * 0.61, 0.35), (0, 0, 0.56), (0, k * 0.47, 1.05)], 0.034, c)
    return m.data()


def signal(state, active=False):
    m = Mesh()
    if active:
        m.block((0, 0, 0), (0.736, 0.29, 1.744), "528dea", 3)
    m.block((0, 0, 0), (0.63, 0.31, 1.62), "414756")
    m.block((0, -0.176, 0), (0.55, 0.06, 1.53), "264e86" if active else "272931")
    for j, col in enumerate(["ff2638", "ffb023", "00da80"]):
        z = 0.49 - 0.49 * j
        m.oval((0, -0.206, z), (0.216, 0.053, 0.216), "171b22")
        m.oval(
            (0, -0.247, z),
            (0.208, 0.041, 0.208),
            col if j == state else "3b608a" if active else "343841",
            3,
        )
        if j == state:
            m.oval(
                (0, -0.284, z),
                (0.137, 0.015, 0.137),
                ["ff6870", "ffdb7a", "40ffbc"][j],
                3,
            )
    return m.data()
