"""Local metric frame. The longitudinal coordinate follows integrated odometry."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import gaussian_filter1d as smooth

from geometry import CAMERAS, Camera


def vec(h):
    return np.stack((np.sin(h), np.cos(h)), axis=-1)


def right(h):
    return np.stack((np.cos(h), -np.sin(h)), axis=-1)


def rotation(h):
    return np.stack((right(h), vec(h)), axis=-2)


def read(path):
    return json.loads(path.read_text())


class Drive:
    def __init__(self, folder):
        self.root = Path(folder)
        self.feeds = {
            k: read(self.root / (k + ".json"))
            for k in read(self.root / "source.json")["cameras"]
        }
        a = np.load(self.root / "motion.npy")
        self.t = a[:, 0]
        self.speed = smooth(a[:, 2], 1.7)
        self.brake = a[:, 4]
        self.turn = a[:, 6:8]
        self.heading = smooth(np.unwrap(np.radians(a[:, 3])), 4)
        self.heading -= self.heading[0]
        self.s = cumulative_trapezoid(abs(self.speed), self.t, initial=0)
        self.xy = cumulative_trapezoid(
            vec(self.heading) * self.speed[:, None], self.t, axis=0, initial=0
        )
        self.highway = bool(np.percentile(self.speed, 80) > 19)
        self.cameras = dict(CAMERAS)
        if self.highway:
            self.cameras["front"] = Camera((0, 0.66, 1.29), 0, 0.08, 805)
        self.grid = np.arange(-40, self.s[-1] + 85)
        self.h = np.interp(self.grid, self.s, self.heading)
        self.center = self.at(self.grid)
        self.normal = right(self.h)
        self.times = {k: np.array([r["t"] for r in d]) for k, d in self.feeds.items()}

    def at(self, s):
        xy = np.stack([np.interp(s, self.s, col) for col in self.xy.T], axis=-1)
        return (
            xy
            + np.minimum(0, s)[..., None] * vec(self.heading[0])
            + np.maximum(0, s - self.s[-1])[..., None] * vec(self.heading[-1])
        )

    def toxy(self, s, x):
        return (
            self.at(s)
            + right(np.interp(s, self.s, self.heading)) * np.asarray(x)[..., None]
        )

    def pose(self, t):
        s = np.interp(t, self.t, self.s)
        h = np.interp(t, self.t, self.heading)
        return s, self.at(s), h

    def frame(self, k, i, seg=False):
        return cv.imread(
            str(self.root / k / (str(i) + (".png" if seg else ".jpg"))), 0 if seg else 1
        )


def collect(d):
    # Pool sensor evidence on a ribbon along the recorded trajectory. Each bin is 1 m by 10 cm.
    xs = np.arange(-22, 22.01, 0.1)
    shape = (len(d.grid), len(xs))
    road, seen, paint, yellow, lanes, bar, frontpaint, ochre = np.zeros(
        (8, *shape), np.float32
    )
    for name, rows in d.feeds.items():
        if name not in ("front", "left_pillar", "right_pillar", "back"):
            continue
        cam = d.cameras[name]
        last = -100
        for i in range(0, len(rows), 3):
            row = rows[i]
            s, pos, h = d.pose(row["t"])
            if s - last < 0.55:
                continue
            last = s
            forward = name == "front"
            if name in ("front", "back"):
                lens = cam if forward else Camera(cam.xyz, 180, 2.5, 360)
                for score, line in row.get("lanes", []):
                    pts = []
                    for u, v in line:
                        pt = lens.ground(u, v)
                        if pt is not None and 4 < abs(pt[1]) < 24 and abs(pt[0]) < 10:
                            pts.append(pt)
                    if len(pts) < 5:
                        continue
                    pts = np.array(pts) @ rotation(h) + pos
                    j = np.rint(s + (pts - pos) @ vec(h) + 40).astype(int)
                    x = np.einsum("ij,ij->i", pts - d.center[j], d.normal[j])
                    k = np.clip(np.rint(x * 10 + 220).astype(int), 0, 440)
                    lanes[j, k] += score * (1 if forward else 0.35)
            if name == "back":
                continue
            seg = d.frame(name, i, True)
            im = d.frame(name, i)
            j = np.arange(
                round(s) + 40 + (5 if forward else -4),
                round(s) + 40 + (33 if forward else 11),
            )
            coords = (
                d.center[j, None, :] + xs[None, :, None] * d.normal[j, None, :] - pos
            ) @ rotation(h).T
            u, v, z = cam.image(coords[:, :, 0], coords[:, :, 1])
            valid = (z > 1) & (u > 10) & (u < 630) & (v > 212) & (v < 386)
            u = u.astype("f")
            v = v.astype("f")
            cls = cv.remap(
                seg,
                u * (seg.shape[1] / 640) - 0.5,
                v * (seg.shape[0] / 416) - 0.5,
                cv.INTER_NEAREST,
            )
            drive = (cls == 0) | ((cls >= 13) & (cls <= 18))
            wt = valid * (
                np.clip(12 / (np.maximum(z, 1)), 0.35, 1) if forward else 0.85
            )
            road[j] += drive * wt
            seen[j] += wt
            rgb = cv.remap(im, u, v, cv.INTER_LINEAR).astype("f")
            g = rgb[:, :, 1]
            y = (rgb[:, :, 0] < g * 0.72) & (rgb[:, :, 2] > g * 0.99) & (g > 90)
            yellow[j] += y * wt
            diff = g - (np.roll(g, 4, 1) + np.roll(g, -4, 1)) * 0.5
            paint[j] += np.clip((diff - 10) / 33, 0, 1) * wt * (cls == 0)
            if forward:
                ochre[j] += (
                    (rgb[:, :, 2] + g - 2 * rgb[:, :, 0] > 84)
                    & (g > 115)
                    & (rgb[:, :, 2] > 0.80 * g)
                    & (cls == 0)
                ) * wt
                frontpaint[j] += (
                    (np.clip((diff - 11) / 38, 0, 1) + 1.25 * y) * wt * (cls == 0)
                )
                # Cross-street stop and crossing stripes have strong transverse contrast.
                score = g - (np.roll(g, 1, 0) + np.roll(g, -1, 0)) * 0.5
                score[[0, -1]] = 0
                bar[j] += np.clip((score - 11) / 30, 0, 1) * wt * (cls <= 1)
    out = {
        "ochre": ochre,
        "frontpaint": frontpaint,
        "road": road / (seen + 0.01),
        "seen": seen,
        "paint": paint / (seen + 0.1),
        "yellow": yellow / (seen + 0.1),
        "lanes": lanes,
        "bar": bar / (seen + 0.1),
    }
    np.savez_compressed(d.root / "surface.npz", **out)
    return out
