"""Fit boundary and marking splines. Optional reviewed junctions use integrated travel in metres."""

from scipy.interpolate import PchipInterpolator
from scipy.ndimage import label, median_filter

from world import Path, collect, cv, np, smooth


def runs(mask):
    lab, n = label(mask)
    for i in range(1, n + 1):
        a = np.flatnonzero(lab == i)
        yield a[0], a[-1]


def fill(x, ok, default):
    return (
        np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
        if ok.any()
        else np.full(len(x), default)
    )


def traffic(d):
    # Group front-facing heads by range, then infer lamp state from actual RGB observations.
    observations = []
    for i, row in enumerate(d.feeds["front"]):
        im = None
        for c, p, x, y, w, h in row.get("signals", []):
            if c != 9 or p < 0.16 or w < 5 or h < 8 or y + h > 213 or w > h * 1.14:
                continue
            if im is None:
                im = d.frame("front", i)
            roi = im[
                max(0, int(y) - 2) : int(y + h + 2), max(0, int(x) - 1) : int(x + w + 1)
            ]
            if not roi.size:
                continue
            b, g, r = cv.split(roi.astype("f"))
            values = [
                np.max(r - 0.65 * g - 0.35 * b),
                np.max(np.minimum(r, g * 1.36) - b - 0.25 * r),
                np.max(g - 0.88 * r - 0.12 * b),
            ]
            color = int(np.argmax(values))
            if values[color] < 63:
                continue
            s, _, _ = d.pose(row["t"])
            u = x + w / 2
            z = 805 * 0.48 / (w + 0.3)
            if z > 82 or z < 7:
                continue
            observations.append(
                [row["t"], s + 0.66 + z, (u - 320) * z / 805, color, p, y + h / 2]
            )
    if not observations:
        return []
    obs = np.array(observations)
    groups = []
    # Split on sustained time gaps between approaches.
    for group in np.split(obs, np.flatnonzero(np.diff(obs[:, 0]) > 1.8) + 1):
        central = group[(abs(group[:, 2]) < 2.9) & (group[:, 5] < 170)]
        if len(central) < 5:
            continue
        z = np.median(central[:, 1])
        heads = []
        for lo, hi in [(-10, -2.9), (-2.9, 2.9), (2.9, 10)]:
            a = group[
                (group[:, 2] > lo) & (group[:, 2] <= hi) & (abs(group[:, 1] - z) < 22)
            ]
            if len(a) < 4:
                continue
            phases = []
            for j, t in enumerate(a[:, 0]):
                near = a[abs(a[:, 0] - t) < 0.37]
                color = int(
                    np.argmax(
                        np.bincount(
                            near[:, 3].astype(int), weights=near[:, 4], minlength=3
                        )
                    )
                )
                if not phases or phases[-1][1] != color:
                    phases.append([float(t), color])
            heads.append(
                {
                    "x": float(np.median(a[:, 2])),
                    "high": bool(np.median(a[:, 5]) < np.median(central[:, 5]) + 18),
                    "phases": phases,
                }
            )
        if heads:
            groups.append({"s": float(z), "heads": heads})
    return groups


class Map:
    def __init__(self, d, review=None):
        self.d = d
        data = Path(d.root / "surface.npz")
        m = dict(np.load(data)) if data.exists() else collect(d)
        self.lights = traffic(d)
        n = len(d.grid)
        x = np.arange(441) / 10 - 22
        seg = smooth(smooth(m["road"], 3, axis=0), 5, axis=1)
        self.free = d.highway
        self.divided = not d.highway
        edges = []
        for sign in (-1, 1):
            side = seg[:, 220::sign]
            out = side < 0.47
            width = np.argmax(out, axis=1) / 10
            width[~np.any(out, axis=1)] = 22
            edges.append(width)
        raw = smooth(m["paint"] + 0.38 * m["lanes"] + m["yellow"], 3, axis=1)
        if self.free:
            # Recover wrapped lane phase through lane changes using a circular mean.
            strong = smooth(m["frontpaint"] + 0.42 * m["lanes"], 2, axis=1)
            strong[:, abs(x) > 4.9] = 0
            strong *= np.exp(-((x / 3.35) ** 4))
            phase = smooth((strong * np.exp(2j * np.pi * (x + 1.83) / 3.66)).sum(1), 10)
            ok = abs(phase) > 0.38
            offset = np.unwrap(np.angle(phase[ok])) * 3.66 / (2 * np.pi)
            if len(offset):
                offset -= 3.66 * round(np.median(offset[:12]) / 3.66)
                self.axis = np.interp(d.grid, d.grid[ok], offset)
                self.axis -= 0.5 * np.clip(
                    self.axis - 3.66 * np.round(self.axis / 3.66), -0.48, 0.48
                )
            else:
                self.axis = np.zeros(n)
            self.spacing = 3.66
            self.offsets = self.spacing * (np.arange(-1, 5) + 0.5)
            self.left = -smooth(np.clip(edges[0], 3, 9), 13)
            self.right = smooth(np.clip(edges[1], 8, 21), 21)
            self.junctions = []
            self.leftmark = (
                round(np.median((-edges[0] - self.axis + 2.6) / 3.66) - 0.5) * 3.66
                + 1.83
            )
        else:
            r = smooth(raw, 7, axis=0)
            lines = []
            for sign in (-1, 1):
                v = r * np.exp(-(((x - sign * 1.55) / 0.72) ** 2))
                v[:, abs(x) < 0.9] = 0
                q = x[v.argmax(1)]
                lines.append(smooth(fill(q, v.max(1) > 0.064, sign * 1.55), 5))
            self.axis = (lines[0] + lines[1]) / 2
            self.spacing = np.clip(lines[1] - lines[0], 2.95, 3.65)
            self.left = -smooth(
                median_filter(
                    fill(edges[0], (edges[0] > 3.3) & (edges[0] < 8.5), 4.8), 13
                ),
                4,
            )
            self.right = smooth(
                median_filter(
                    fill(edges[1], (edges[1] > 2.1) & (edges[1] < 6.5), 4.7), 15
                ),
                5,
            )
            self.junctions = []
            intersect = (edges[0] > 7.9) & (edges[1] > 6.0)
            for i, j in runs(smooth(intersect.astype(float), 2) > 0.42):
                if (
                    5 <= j - i <= 38
                    and d.grid[i] < d.s[-1]
                    and "left_pillar" in d.feeds
                ):
                    self.junctions.append([float(d.grid[i]), float(d.grid[j])])
            for light in self.lights:
                z = light["s"]
                if not any(a - 5 < z < b + 10 for a, b in self.junctions):
                    self.junctions.append([z - 17, z - 2])
            yellow = smooth(smooth(m.get("ochre", m["yellow"]), 1, axis=1), 4, axis=0)
            yellow[:, (x > -0.55) | (x < -5.6)] = 0
            valid = yellow.max(axis=1) > 0.12
            if not review and valid.sum() > min(32, 0.21 * d.s[-1]):
                self.divided = False
                center = fill(x[yellow.argmax(axis=1)], valid, -1.8)
                center = smooth(median_filter(center, size=13), 7)
                self.double = center
                self.left = np.minimum(-9.0, center - 7.5)
                self.right = smooth(
                    median_filter(
                        fill(edges[1], (edges[1] > 2.3) & (edges[1] < 8.4), 4.5), 11
                    ),
                    6,
                )
        if review:
            if "junctions" in review:
                self.junctions = review["junctions"]
            if "bounds" in review:
                s, l, r = np.array(review["bounds"]).T
                for k, q in [("left", l), ("right", r)]:
                    anchor = PchipInterpolator(s, q)(np.clip(d.grid, s[0], s[-1]))
                    setattr(
                        self,
                        k,
                        anchor + np.clip(getattr(self, k) - anchor, -0.45, 0.45) * 0.35,
                    )
            if "signals" in review:
                old = self.lights
                self.lights = []
                for z, heads in review["signals"]:
                    if not old:
                        continue
                    match = min(old, key=lambda l: abs(l["s"] - z))
                    if abs(z - match["s"]) > 25:
                        continue
                    projected = []
                    for x, high in heads:
                        source = min(match["heads"], key=lambda a: abs(a["x"] - x))
                        projected.append(
                            {"x": x, "high": high, "phases": source["phases"]}
                        )
                    self.lights.append({"s": z, "heads": projected})
            self.diamonds = review.get("diamonds", [])
            if "leftmark" in review:
                self.leftmark = review["leftmark"]
                self.right = self.axis + review["lanes"] * 3.66 + self.leftmark + 1.6
                self.left = np.minimum(self.left, self.axis + self.leftmark - 1.25)
        self.junctions.sort()
        self.axis = smooth(self.axis, 3)
        if self.free:
            self.left = np.minimum(self.left, self.axis + self.leftmark - 1.0)
            self.right = np.maximum(self.right, self.axis + self.leftmark + 7.8)
        self.lines = []
        if self.free:
            for j in range(8):
                x = self.axis + self.leftmark + 3.66 * j
                if (x < self.right - 0.45).mean() > 0.3:
                    self.lines.append((x, "yellow" if j == 0 else "dash"))
        else:
            self.lines = [
                (self.axis - self.spacing / 2, "dash"),
                (self.axis + self.spacing / 2, "solid"),
            ]
            extra = self.axis - self.spacing * 1.5
            if (extra > self.left + 0.75).any():
                self.lines.append((extra, "pocket"))
        if not self.free and not self.divided:
            self.lines = [
                (self.double - 0.1, "yellow"),
                (self.double + 0.1, "yellow"),
                (self.axis + self.spacing / 2, "solid"),
                (self.double - 3.5, "dash"),
            ]
        self.turns = []
        if self.divided:
            for a, b in self.junctions:
                if np.interp(a - 8, d.grid, self.left) < -6.2:
                    self.turns.append(a - 9)

    def sample(self, s, a):
        return np.interp(s, self.d.grid, a)

    def lanes_at(self, s):
        return [self.sample(s, q) for q, kind in self.lines if kind != "pocket"]
