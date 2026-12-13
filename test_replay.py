"""Regression tests for the supplied recordings and metric projection."""

import struct
import unittest

import numpy as np

from geometry import CAMERAS
from mesh import car
from perceive import DrivingLanes, Road, RoadUsers, Signals, sei
from replay import ROOT, restore
from scenery import build
from screen import Screen
from tracking import actors


class ReplayTests(unittest.TestCase):
    def test_sei(self):
        payload = b"BBBi" + b"\x08\x01\x18\xac\x02\x25" + struct.pack("<f", 7.5)
        self.assertEqual(sei(bytes([len(payload)]) + payload), {1: 1, 3: 300, 4: 7.5})
        self.assertEqual(sei(b"no metadata"), {})

    def test_calibration_round_trip(self):
        for cam in CAMERAS.values():
            xy = cam.origin[:2] + cam.basis[-1, :2] * 9
            u, v, _ = cam.image(*xy)
            np.testing.assert_allclose(cam.ground(u, v), xy, atol=1e-6)

    def test_networks(self):
        blank = np.full((416, 640, 3), 114, dtype=np.uint8)
        for cls in [RoadUsers, DrivingLanes, Signals]:
            self.assertIsInstance(cls().run(blank), list)
        self.assertEqual(Road().run(blank).shape, (88, 144))

    def test_geometry(self):
        for kind in ["ego", "sedan", "suv", "pickup", "van", "truck"]:
            data = car(kind)
            self.assertEqual(data.shape[1], 10)
            self.assertTrue(np.isfinite(data).all())
            self.assertEqual(len(data) % 3, 0)

    def test_scenes(self):
        for path in (ROOT / "scenes").glob("*.json"):
            d, r, tracks = restore(path)
            self.assertTrue(np.all(np.diff(d.t) > 0))
            self.assertTrue(np.all(np.diff(d.s) >= 0))
            self.assertTrue(np.isfinite(build(r)).all())
            self.assertTrue(np.all(r.left < r.right))
            for a in tracks:
                self.assertTrue(np.all(np.diff(a["t"]) > 0), a["id"])
                self.assertTrue(np.isfinite(a["xy"]).all())
                self.assertEqual(len(a["xy"]), len(a["t"]))
            for t in np.linspace(0, d.t[-1], 60):
                visible = list(actors(d, tracks, t))
                self.assertEqual(len(visible), len({j[0]["id"] for j in visible}))

    def test_city_stop(self):
        d, r, tracks = restore(ROOT / "scenes" / "City.json")
        phase = min(r.lights[1]["heads"], key=lambda a: abs(a["x"]))
        self.assertEqual(Screen.state(phase, 38.7), 0)
        self.assertEqual(Screen.state(phase, 39.6), 2)
        self.assertLess(np.linalg.norm(d.pose(38)[1] - d.pose(30)[1]), 0.1)
        self.assertTrue(any(a["style"] == "walker" for a in tracks))

    def test_four_cameras(self):
        _, r, _ = restore(ROOT / "scenes" / "FourCamera.json")
        self.assertFalse(r.divided)
        self.assertEqual(len(r.junctions), 1)
        self.assertEqual(sum(kind == "yellow" for _, kind in r.lines), 2)

    def test_highway_handoff(self):
        d, r, tracks = restore(ROOT / "scenes" / "Freeway.json")
        self.assertGreater(r.axis[380] - r.axis[40], 3)
        lead = max(tracks, key=lambda a: a["n"])
        self.assertGreater(lead["t"][-1] - lead["t"][0], 58)
        self.assertIn("left_pillar", lead["views"])
        self.assertIn("front", lead["views"])
        self.assertGreater(d.s[-1], 1600)
