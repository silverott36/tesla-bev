from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    xyz: tuple
    heading: float
    pitch: float
    focal: float
    roll: float = 0.0
    fisheye: bool = False

    def __post_init__(self):
        self.origin = np.array(self.xyz)
        a, p, r = np.radians([self.heading, self.pitch, self.roll])
        right = np.array([np.cos(a), -np.sin(a), 0.0])
        up = np.array([np.sin(p) * np.sin(a), np.sin(p) * np.cos(a), np.cos(p)])
        return_axis = np.array(
            [np.cos(p) * np.sin(a), np.cos(p) * np.cos(a), -np.sin(p)]
        )
        self.basis = np.stack(
            [
                right * np.cos(r) + up * np.sin(r),
                up * np.cos(r) - right * np.sin(r),
                return_axis,
            ]
        )

    def ray(self, u, v):
        ax = (u - 320) / self.focal
        ay = (208 - v) / self.focal
        if self.fisheye:
            theta = np.hypot(ax, ay)
            vec = np.array(
                [
                    ax * np.sinc(theta / np.pi),
                    ay * np.sinc(theta / np.pi),
                    np.cos(theta),
                ]
            )
        else:
            vec = np.array([ax, ay, 1.0])
        return vec @ self.basis

    def ground(self, u, v):
        ray = self.ray(u, v)
        if ray[2] >= -0.016:
            return None
        return self.origin[:2] - ray[:2] * self.origin[2] / ray[2]

    def image(self, x, y):
        pts = np.stack(np.broadcast_arrays(x, y, 0), axis=-1) - self.origin
        u, v, z = np.moveaxis(pts @ self.basis.T, -1, 0)
        if self.fisheye:
            rad = np.hypot(u, v)
            k = np.arctan2(rad, z) / np.maximum(rad, 1e-8)
        else:
            k = 1 / np.maximum(z, 0.005)
        return self.focal * u * k + 320, 208 - self.focal * v * k, z


CAMERAS = {
    "front": Camera((0, 0.66, 1.29), 0, 0.85, 805),
    "back": Camera((0, -2.24, 0.68), 180, 32.0, 215, 0, True),
    "left_pillar": Camera((-0.90, -0.23, 1.18), -69, 1.8, 302, 1.0),
    "right_pillar": Camera((0.90, -0.23, 1.18), 69, 1.8, 302, -1.0),
    "left_repeater": Camera((-0.93, 1.46, 0.76), -137, 3.9, 306, -1.0),
    "right_repeater": Camera((0.93, 1.46, 0.76), 137, 3.9, 306, 1.0),
}
