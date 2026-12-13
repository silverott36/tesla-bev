from mesh import Mesh
from roads import runs
from world import np, right

ROAD = "f6f6f8"
INK = "b3b4b7"
CURB = "c3c4c7"


def build(r):
    d = r.d
    m = Mesh()
    s = np.arange(-39, d.s[-1] + 83, 0.5)

    def stripe(s, l, h, z, c, mat=3, dy=0):
        s, l, h = np.broadcast_arrays(s, l, h)
        p = d.toxy(s, l)
        q = d.toxy(s + dy, h)
        data = np.stack((np.c_[p, s * 0 + z], np.c_[q, s * 0 + z]), axis=1)
        m.surface(data, c, mat, [0, 0, 1])

    stripe(s, -42, 42, -0.055, "d0d0d2")
    left = r.sample(s, r.left)
    right = r.sample(s, r.right)
    # A divided city boulevard gets a second carriageway beyond the median.
    if r.divided:
        opp = np.minimum(-8.25, left - 1.12)
        stripe(s, opp - 9, opp, 0, ROAD)
        for dx in (-3.42, -6.84):
            for i in range(0, len(s) - 6, 18):
                if not any(a - 3 < s[i] < b for a, b in r.junctions):
                    stripe(
                        s[i : i + 7],
                        opp[i : i + 7] + dx - 0.06,
                        opp[i : i + 7] + dx + 0.06,
                        0.009,
                        INK,
                    )

    mask = np.ones(len(s), bool)
    for a, b in r.junctions:
        mask &= (s < a) | (s > b)
        dist = np.maximum(np.maximum(a - s, s - b), 0)
        flare = 4 - np.sqrt(np.maximum(0, 16 - (4 - np.minimum(4, dist)) ** 2))
        left -= flare * 0.20
        right += flare
        if r.divided:
            opp += flare * 0.20
        t = np.linspace(a, b, 47)
        stripe(t, -32, 32, 0.004, ROAD)
        for u, k in [(a, 1), (b, -1)]:
            for shift in [0, 2.16]:
                v = u + shift * k
                stripe([v - 0.08, v + 0.08], -17, 7.94, 0.021, "cacbcd")
            v = u - k * 0.48
            stripe(
                [v - 0.16, v + 0.16],
                -7.5 if k > 0 else -17,
                3.35 if k > 0 else -8,
                0.023,
                INK,
            )
            for x1, x2 in [(-32, -12), (8, 32)]:
                stripe([u - 0.12, u + 0.12], x1, x2, 0.03, CURB)
        for x1, x2 in [(-32, -17), (8, 32)]:
            v = (a + b) / 2
            for off in [-0.105, 0.105]:
                stripe(
                    [v + off - 0.052, v + off + 0.052],
                    x1 + 2.45 if x1 > 0 else x1,
                    x2 - 2.45 if x2 < 0 else x2,
                    0.012,
                    "dfc04e",
                )
            for xx in (x2 - 2.3, x2) if x1 < 0 else (x1, x1 + 2.3):
                stripe([a + 0.35, b - 0.35], xx, xx + 0.135, 0.013, "bcbec2")
    stripe(s, left, right, 0, ROAD)
    if r.divided:
        stripe(s, opp - 1.0, opp, 0.001, ROAD)
    for j, k in runs(mask):
        if k <= j:
            continue
        t = s[j : k + 1]
        if r.divided:
            stripe(t, opp[j : k + 1] - 0.14, opp[j : k + 1] - 0.025, 0.012, "e8cf6e")
        for x, sign in [(left[j : k + 1], -1), (right[j : k + 1], 1)] + (
            [] if not r.divided else [(opp[j : k + 1], 1)]
        ):
            stripe(t, x, x - 0.19 * sign, 0.006, "e6e6e9")
            stripe(t, x, x + 0.16 * sign, 0.027, CURB)
            if r.free:
                # Median rail, with cap and footing.
                if sign < 0:
                    p = d.toxy(t, x)
                    q = d.toxy(t, x - 0.19)
                    m.surface(
                        np.stack(
                            (np.c_[p, t * 0 + 0.02], np.c_[q, t * 0 + 0.65]), axis=1
                        ),
                        "bfc0c3",
                        3,
                    )
                    stripe(t, x - 0.44, x - 0.19, 0.655, "d9dadd")
            else:
                p = d.toxy(t, x)
                m.surface(
                    np.stack((np.c_[p, t * 0 + 0.016], np.c_[p, t * 0 + 0.12]), axis=1),
                    "b5b6b8",
                    3,
                )
                stripe(t, x, x + 0.12 * sign, 0.123, "d6d7d9")
    for q, kind in r.lines:
        x = r.sample(s, q)
        valid = mask & (x > left + 0.35) & (x < right - 0.21)
        if kind in ("dash", "pocket"):
            valid &= ((s + 1) % (12.0 if r.free else 9.0)) < 3.3
        w = 0.072 if r.free else 0.062
        for j, k in runs(valid):
            if k <= j:
                continue
            ii = slice(j, k + 1)
            stripe(
                s[ii],
                x[ii] - w,
                x[ii] + w,
                0.015,
                "ebc642" if kind == "yellow" else INK,
            )
    if r.free:
        for z in getattr(r, "diamonds", []):
            x = r.sample(z, r.axis) + r.leftmark + 1.83
            for side in (-1, 1):
                stripe(
                    [z - 1.57, z, z + 1.57],
                    np.array([x, x + side * 0.68, x]) - 0.067,
                    np.array([x, x + side * 0.68, x]) + 0.067,
                    0.022,
                    INK,
                )
    for z in r.turns:
        # Curved turn-lane arrow, local forward to left.
        x = r.sample(z, r.left) + 1.55
        t = np.linspace(0, np.pi / 2, 20)
        stripe([z - 1.25, z], x - 0.105, x + 0.105, 0.016, INK)
        stripe(
            z + 0.73 * np.sin(t),
            x - 0.73 + 0.63 * np.cos(t),
            x - 0.73 + 0.84 * np.cos(t),
            0.018,
            INK,
            dy=0,
        )
        stripe(
            [z + 0.29, z + 0.73, z + 1.17],
            [x - 0.60, x - 1.25, x - 0.60],
            x - 0.59,
            0.019,
            INK,
        )
    return m.data()


def path(d, s, stop):
    m = Mesh()
    dist = np.arange(0, 63.1, 0.5)
    route = s + dist
    p = d.at(route)
    # Extend the last stable direction where the recording ends mid-drive.
    sides = right(np.interp(route, d.s, d.heading))
    uv = np.linspace(-1, 1, 9)
    points = p[:, None, :] + sides[:, None, :] * uv[None, :, None] * 0.965
    pts = np.dstack((points, np.full(points.shape[:2], 0.035)))
    m.surface(
        pts,
        "2586f4",
        5,
        np.stack(np.broadcast_arrays(uv, dist[:, None], stop), axis=-1),
    )
    return m.data()
