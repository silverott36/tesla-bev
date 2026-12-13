"""Multi-view object trajectories in the local odometry frame."""

from collections import Counter

from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment

from world import np, right, rotation, smooth, vec


def iou(a, b):
    area = np.prod(
        np.maximum(
            0, np.minimum(a[:2] + a[2:], b[:2] + b[2:]) - np.maximum(a[:2], b[:2])
        )
    )
    return area / (a[2] * a[3] + b[2] * b[3] - area + 1e-6)


def detections(d, name, i):
    row = d.feeds[name][i]
    data = list(row["objects"])
    for item in row.get("signals", []):
        if item[0] == 0 and not any(
            iou(np.array(item[2:]), np.array(v[2:])) > 0.3 for v in data if v[0] == 0
        ):
            data.append(item)
    cam = d.cameras[name]
    front = name == "front"
    rear = name == "back"
    _s, pos, yaw = d.pose(row["t"])
    for c, p, x, y, w, h in data:
        u, v = x + w / 2, y + h
        person = c == 0
        group = 0 if person else 1 if c in [1, 3] else 2
        if p < (0.33 if person else 0.225) or w < 5 or h < (18 if front else 14):
            continue
        if person and (w / h > 0.84 or d.highway and rear):
            continue
        if rear and (v > 292 or u < 62 or u > 578 or h > 160):
            continue
        if "repeater" in name and (u < 42 or u > 598):
            continue
        if d.highway and "pillar" in name and v < 203:
            continue
        ray = cam.ray(u, min(415, v))
        unit = ray[:2] / np.linalg.norm(ray[:2])
        head = cam.ray(u, y)
        rise = head[2] / np.linalg.norm(head[:2]) - ray[2] / np.linalg.norm(ray[:2])
        if rise <= 0.007:
            continue
        tall = c in (5, 7) and h / w > 0.94
        height = (
            1.69
            if person
            else 1.53
            if group == 1
            else 2.95
            if tall
            else 1.79
            if c == 7 or h / w > 0.85
            else 1.52
        )
        scale = height / rise
        ground = cam.ground(u, v)
        geo = np.linalg.norm(ground - cam.origin[:2]) if ground is not None else scale
        if not front and not rear and h < 42 and v < 194:
            continue
        if geo > scale * 2 and v < 192:
            continue
        alpha = 0.77 if person else 0.42 if front else 0.58 if rear else 0.46
        if h > 210:
            alpha = 0.12
        geo = np.clip(geo, 0.63 * scale, 1.42 * scale)
        distance = geo * (1 - alpha) + scale * alpha
        length = (
            0.18
            if person
            else 0.7
            if group == 1
            else (2.15 if not tall else 3.35) * abs(unit[1]) + 0.76 * abs(unit[0])
        )
        xy = cam.origin[:2] + unit * (distance + length)
        if front and group == 2:
            xy[0] = unit[0] * (distance + 0.9)
        if group == 2 and not front and not rear:
            if "pillar" in name and (w > 270 or h > 220):
                xy[0] = np.sign(xy[0]) * np.clip(abs(xy[0]), 2.85, 4.6)
                if x < 6:
                    xy[1] += 1.1 * np.sign(cam.heading)
                elif x + w > 634:
                    xy[1] -= 1.1 * np.sign(cam.heading)
            if "repeater" in name and abs(xy[0]) < 2.9 and xy[1] > -6:
                xy[0] = np.sign(cam.heading) * 3.15
        if (
            not np.isfinite(xy).all()
            or abs(xy[0]) > 19
            or xy[1] < -24
            or xy[1] > (76 if d.highway else 60)
        ):
            continue
        if abs(xy[0]) < (1.18 if person else 1.65) and -4 < xy[1] < 3.8:
            continue
        if group == 2 and front and w / h < 0.49:
            continue
        quality = (
            (0.44 if x < 4 or x + w > 636 else 1) * (0.5 + p) * (0.77 if rear else 1)
        )
        yield {
            "x": xy @ rotation(yaw) + pos,
            "local": xy,
            "p": p,
            "c": c,
            "g": group,
            "b": np.array([x, y, w, h]),
            "cam": name,
            "q": quality,
            "style": "walker"
            if person
            else "cycle"
            if group == 1
            else "bus"
            if c == 5
            else "truck"
            if tall
            else "pickup"
            if c == 7
            else "suv"
            if h / w > 0.86
            else "sedan",
        }


def measure(d):
    times = np.arange(0.055, d.t[-1], 1 / 9)
    tracks = []
    for n, t in enumerate(times):
        _s, _pos, h = d.pose(t)
        active = [a for a in tracks if n - a["n"] <= 8]
        for a in active:
            a["obs"] = []
        for name, tt in d.times.items():
            i = np.argmin(abs(tt - t))
            if abs(tt[i] - t) > 0.072:
                continue
            obs = list(detections(d, name, i))
            if not obs:
                continue
            costs = np.full((len(active), len(obs)), 100.0)
            for j, a in enumerate(active):
                dt = n - a["n"]
                pred = a["x"] + a["v"] * dt
                if a["obs"]:
                    pred = a["obs"][0]["x"]
                old = a["views"].get(name)
                for k, o in enumerate(obs):
                    if o["g"] != a["g"]:
                        continue
                    delta = (o["x"] - pred) @ rotation(h).T
                    r = np.linalg.norm(o["local"])
                    overlap = iou(o["b"], old[1]) if old and n - old[0] <= 3 else 0
                    gate = (
                        (0.78 if o["g"] == 0 else 1.6)
                        + min(1.0, r * 0.025)
                        + max(dt - 1, 0) * 0.2
                    )
                    err = np.hypot(delta[0] / gate, delta[1] / (gate * 1.6 + r * 0.096))
                    if err < 1 or (overlap > 0.28 and err < 2.6):
                        costs[j, k] = err * (1 - overlap) - overlap + 0.045 * dt
            used = set()
            for j, k in zip(*linear_sum_assignment(costs)):
                if costs[j, k] > 1.16:
                    continue
                active[j]["obs"].append(obs[k])
                used.add(k)
            for k, o in enumerate(obs):
                if k in used or o["p"] < 0.28:
                    continue
                v = (
                    vec(h) * np.interp(t, d.t, d.speed) / 9
                    if d.highway
                    else np.zeros(2)
                )
                a = {
                    "n": n,
                    "g": o["g"],
                    "x": o["x"],
                    "v": v,
                    "obs": [o],
                    "history": [],
                    "views": {},
                }
                tracks.append(a)
                active.append(a)
        for a in active:
            if not a["obs"]:
                continue
            for o in a["obs"]:
                a["views"][o["cam"]] = (n, o["b"])
            best = max(a["obs"], key=lambda o: o["q"])
            x = np.average(
                [o["x"] for o in a["obs"]],
                axis=0,
                weights=[o["q"] ** 3 for o in a["obs"]],
            )
            dt = max(1, n - a["n"])
            v = (x - a["x"]) / dt
            a["v"] = a["v"] * 0.72 + v * 0.28
            a["x"] = x
            a["n"] = n
            a["history"].append((n, x, best))
    return times, tracks


def solve(d):
    times, tracks = measure(d)
    out = []
    for idx, a in enumerate(tracks):
        obs = a["history"]
        g = a["g"]
        if len(obs) < (4 if g == 2 else 3) or max(o["p"] for _, _, o in obs) < (
            0.42 if g == 2 else 0.46
        ):
            continue
        ticks, xy, items = zip(*obs)
        ticks = np.array(ticks)
        xy = np.array(xy)
        t = times[ticks]
        s, pos, yaw = d.pose(t)
        # Reject isolated depth outliers before smoothing in metres.
        local = np.einsum("nij,nj->ni", rotation(yaw), xy - pos)
        l = np.median(local, axis=0)
        if d.highway and np.median(abs(local[:, 0])) > 16:
            continue
        if d.highway and np.median(local[:, 0]) < -5 and np.median(s) > 200:
            continue
        if g == 0 and np.median(abs(local[:, 0])) < 1.7 and np.median(local[:, 1]) < 0:
            continue
        style = Counter(o["style"] for o in items).most_common(1)[0][0]
        if (
            g == 2
            and style == "sedan"
            and sum(o["style"] == "suv" for o in items) > 0.36 * len(items)
        ):
            style = "suv"
        if (
            g == 2
            and style in ("truck", "bus", "pickup")
            and np.median(abs(local[:, 0])) < 4.7
            and not d.highway
        ):
            style = "suv"
        mid = np.median(xy, axis=0)
        spread = np.median(np.linalg.norm(xy - mid, axis=1))
        static = not d.highway and (
            spread < (0.54 if g == 0 else 1.75)
            or (g == 2 and 2.2 < l[0] < 5.7 and spread < 3.8)
        )
        approach = (
            static
            and g == 2
            and np.percentile(np.linalg.norm(xy - mid, axis=1), 90) > 6
            and -6 < l[0] < 2
        )
        if approach:
            static = False
            near = np.linalg.norm(xy - mid, axis=1) < 1.45
            xy[near] = mid
        if static:
            pick = np.argsort(np.linalg.norm(local, axis=1))[: max(3, len(t) // 2)]
            xy[:] = np.median(xy[pick], axis=0)
        t0 = t[0]
        t1 = t[-1]
        start = max(0, t0 - (1.55 if static and g == 2 else 0.32))
        end = min(d.t[-1], t1 + (0.77 if static else 0.32))
        if (
            np.median(local[:, 1]) < 0
            and static
            and g == 2
            and np.min(abs(local[:, 1])) > 4
        ):
            start = t0 - 0.13
        ts = np.linspace(start, end, max(3, int((end - start) * 12) + 1))
        dense = np.stack([np.interp(ts, t, col) for col in xy.T], axis=1)
        if not static:
            # Extend velocity through brief occlusions, without extending a stopped car.
            for j, k, mask in [
                (0, min(len(t) - 1, 6), ts < t0),
                (-1, -min(len(t), 7), ts > t1),
            ]:
                vel = (xy[j] - xy[k]) / (t[j] - t[k])
                speed = np.linalg.norm(vel)
                vel *= min(1, (3 if g == 0 else 39) / max(0.01, speed))
                dense[mask] += (ts[mask] - t[j])[:, None] * vel
            med = median_filter(dense, size=(5, 1), mode="nearest")
            dense += np.clip(med - dense, -5, 5)
            sigma = 4.9 if g == 2 else 2.8
            # Linear extension avoids slowdown at endpoints.
            pad = min(len(ts) - 1, 12)
            dense = smooth(
                np.pad(dense, ((pad, pad), (0, 0)), mode="reflect", reflect_type="odd"),
                sigma,
                axis=0,
            )[pad:-pad]
        ss, origin, heading = d.pose(ts)
        loc = np.einsum("nij,nj->ni", rotation(heading), dense - origin)
        v = np.gradient(dense, ts, axis=0)
        speed = np.linalg.norm(v, axis=1)
        angle = np.unwrap(np.arctan2(v[:, 0], v[:, 1]))
        if g == 2:
            if d.highway:
                angle = (
                    heading
                    + np.clip(np.angle(np.exp(1j * (angle - heading))), -0.085, 0.085)
                    * 0.48
                )
            else:
                base = np.interp(ss + loc[:, 1], d.grid, d.h)
                default = base + (np.pi if np.median(loc[:, 0]) < -7.7 else 0)
                if static or np.median(speed) < 2.3:
                    angle = default
                else:
                    relative = np.angle(np.exp(1j * (angle - base)))
                    main = np.angle(np.mean(np.exp(1j * relative)))
                    angle = (
                        base
                        + main
                        + 0.38
                        * np.clip(np.angle(np.exp(1j * (relative - main))), -0.52, 0.52)
                    )
        angle = smooth(np.unwrap(angle), 3)
        out.append(
            {
                "id": idx,
                "style": style,
                "t": ts,
                "xy": dense,
                "h": angle,
                "speed": speed,
                "score": len(t) * np.mean([o["p"] for o in items]),
                "static": static,
                "views": list(a["views"]),
                "n": len(t),
            }
        )
    return out


def actors(d, tracks, t):
    _s, pos, h = d.pose(t)
    used = []
    for a in sorted(tracks, key=lambda q: -q["score"]):
        ts = a["t"]
        if not ts[0] <= t <= ts[-1]:
            continue
        xy = np.array([np.interp(t, ts, col) for col in a["xy"].T])
        x, y = (xy - pos) @ rotation(h).T
        style = a["style"]
        if "park" in a and y > 61:
            continue
        ped = style in ("walker", "cycle")
        if (
            y < -15
            or y > 76
            or abs(x) > 24
            or (abs(x) < (1.2 if ped else 1.85) and abs(y) < (2.9 if ped else 4.4))
        ):
            continue
        angle = np.interp(t, ts, a["h"])
        side = abs(np.sin(angle - h)) > 0.72
        # Test footprint extents in the road frame, including transverse traffic.
        small, large = (
            (0.49, 0.88) if ped else (1.10, 3.18 if style in ("truck", "bus") else 2.58)
        )
        wx, wy = (large, small) if side else (small, large)
        if any(
            abs(x - bx) < wx + bw and abs(y - by) < wy + bl for bx, by, bw, bl in used
        ):
            continue
        used.append((x, y, wx, wy))
        alpha = np.clip(
            min(
                t - ts[0] if ts[0] > 0.01 else 1,
                ts[-1] - t if ts[-1] < d.t[-1] - 0.01 else 1,
            )
            * 3.8,
            0,
            1,
        )
        if "park" in a:
            alpha *= np.clip((61 - y) / 13, 0, 1)
        yield a, xy, angle, np.interp(t, ts, a["speed"]), alpha


def refine(d, r, tracks, review=None):
    """Offline smoothing with lane-relative association across camera gaps."""
    review = review or {}
    # Verified identity links can also resolve ambiguous, completely occluded handoffs.
    lookup = {a["id"]: a for a in tracks}
    for style, *ids in review.get("links", []):
        a = [lookup[k] for k in ids if k in lookup]
        if not a:
            continue
        first = a[0]
        first["style"] = style
        if len(a) == 1:
            continue
        keep = []
        for j, tr in enumerate(a):
            lo = 0 if j == 0 else (tr["t"][0] + a[j - 1]["t"][-1]) * 0.5
            hi = 1e6 if j == len(a) - 1 else (tr["t"][-1] + a[j + 1]["t"][0]) * 0.5
            valid = (tr["t"] >= lo) & (tr["t"] < hi)
            keep.append(np.c_[tr["t"], tr["xy"], tr["h"], tr["speed"]][valid])
        t, x, y, h, v = np.vstack(keep).T
        first.update(
            t=t,
            xy=np.c_[x, y],
            h=h,
            speed=v,
            score=sum(q["score"] for q in a),
            n=sum(q["n"] for q in a),
            views=sorted({cam for q in a for cam in q["views"]}),
        )
        for q in a[1:]:
            del lookup[q["id"]]
    fixed = []
    for a in lookup.values():
        ts = a["t"]
        s, pos, h = d.pose(ts)
        xy = a["xy"]
        x, y = np.einsum("nij,nj->ni", rotation(h), xy - pos).T
        station = s + y
        lat = np.sum(
            (xy - d.at(station)) * right(np.interp(station, d.grid, d.h)), axis=1
        )
        ped = a["style"] in ("walker", "cycle")
        if d.highway and not ped:
            lane = (lat - r.sample(station, r.axis)) / 3.66
            # A real lane transition persists beyond a short-lived change of viewpoint.
            sm = smooth(median_filter(lane, size=9, mode="nearest"), 9)
            median = np.rint(np.median(lane))
            if np.ptp(sm) < 0.82:
                sm = lane * 0 + median
            key = review.get("lane_index", {}).get(str(a["id"]))
            if key is not None:
                sm = lane * 0 + key
            if a["n"] < 17 and max(y) < 25 and min(abs(lat)) > 8:
                continue
            residual = smooth(np.clip(lane - sm, -0.24, 0.24), 7)
            newlat = (sm + 0.31 * residual) * 3.66
            # Smooth range in the ego frame so freeway speed does not bias endpoints.
            dist = smooth(median_filter(y, size=7, mode="nearest"), 6, mode="nearest")
            station = s + dist
            center = r.sample(station, r.axis)
            newlat = np.maximum(newlat, r.leftmark + 1.67)
            a["xy"] = d.toxy(station, center + newlat)
            tangent = np.gradient(a["xy"], ts, axis=0)
            a["h"] = smooth(np.unwrap(np.arctan2(tangent[:, 0], tangent[:, 1])), 6)
            a["speed"] = np.linalg.norm(tangent, axis=1)
        if not d.highway and not ped:
            x0 = np.median(lat)
            parked = (
                2.0 < x0 < 5.55
                and np.ptp(s) > 19
                and np.ptp(station) < 0.72 * np.ptp(s)
            )
            if parked:
                z = np.median(station[np.argsort(abs(y))[: max(4, len(ts) // 4)]])
                if "front" in a["views"] and len(a["views"]) == 1:
                    z = np.median(station[(y < np.percentile(y, 29))])
                if any(lo + 1 < z < hi - 1 for lo, hi in r.junctions):
                    continue
                x0 = np.clip(r.sample(z, r.right) - 1.16, 2.62, 4.1)
                a["xy"][:] = d.toxy(z, x0)
                a["h"][:] = np.interp(z, d.grid, d.h)
                a["speed"][:] = 0
                a["static"] = True
                a["park"] = z
            if a["static"] and (x0 > 7 or x0 < -14):
                z = np.median(station)
                for lo, hi in r.junctions:
                    if lo < z < hi:
                        # Stop before the transverse crossing rather than projecting into its middle.
                        zz = (lo + hi) * 0.5 + np.sign(x0) * max(1.7, (hi - lo) * 0.127)
                        xx = max(x0, 13.2) if x0 > 0 else min(x0, -22.1)
                        a["xy"][:] = d.toxy(zz, xx)
                        a["h"][:] = np.interp(zz, d.grid, d.h) - np.sign(x0) * np.pi / 2
            if -6 < x0 < -2 and np.percentile(abs(lat), 80) < 5:
                a["h"][:] = np.interp(station, d.grid, d.h)
            if (
                -17.6 < x0 < -7
                and r.divided
                and not any(lo < np.median(station) < hi for lo, hi in r.junctions)
            ):
                lane = np.clip(np.rint((-x0 - 10.05) / 3.38), 0, 2)
                cross = -10.05 - lane * 3.38
                longitudinal = station
                if not a["static"]:
                    # Constrain far-side hypotheses to travel with the opposing flow.
                    longitudinal = smooth(
                        np.minimum.accumulate(median_filter(station, 5)), 4
                    )
                    if np.ptp(longitudinal) < 2 and len(ts) < 16:
                        continue
                a["xy"] = d.toxy(
                    longitudinal, cross + 0.23 * np.clip(lat - cross, -1.0, 1.0)
                )
                a["h"] = np.interp(longitudinal, d.grid, d.h) + np.pi
            if abs(x0) > 17.6 and not a["static"] and a["n"] < 12:
                continue
        if ped and np.median(a["speed"]) > 3:
            a["xy"][:] = np.median(xy, axis=0)
            a["speed"][:] = 0
            a["h"][:] = np.median(h)
        fixed.append(a)
    # Consolidate stationary track fragments into one persistent landmark.
    retained = []
    for a in sorted(fixed, key=lambda z: -z["score"]):
        if "park" in a:
            z = a["park"]
            if any(abs(z - b["park"]) < 5.35 for b in retained if "park" in b):
                continue
            a["t"] = np.linspace(
                max(0, np.interp(z - 66, d.s, d.t) - 0.3),
                min(d.t[-1], np.interp(z + 12, d.s, d.t) + 0.2),
                len(a["t"]),
            )
        retained.append(a)
    return retained
