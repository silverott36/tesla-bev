"""Camera sampling and road perception. Time is relative to the front feed."""

import json
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort

from geometry import CAMERAS, Camera

ROOT = Path(__file__).resolve().parent / "models"
W, H = 640, 416
cv.setNumThreads(1)
HZ = 9


def integer(buf, i):
    n = 0
    for shift in range(0, 70, 7):
        b = buf[i]
        i += 1
        n |= (b & 127) << shift
        if b < 128:
            return n, i
    raise ValueError("bad varint")


def sei(packet):
    buf = bytes(packet)[:512].replace(b"\0\0\3", b"\0\0")
    i = buf.find(b"BBBi")
    if i < 1:
        return {}
    end = i + buf[i - 1]
    i += 4
    fields = {}
    while i < end:
        key, i = integer(buf, i)
        wire = key & 7
        if wire == 0:
            v, i = integer(buf, i)
        elif wire in (1, 5):
            v = struct.unpack_from("<d" if wire == 1 else "<f", buf, i)[0]
            i += 8 if wire == 1 else 4
        elif wire == 2:
            n, i = integer(buf, i)
            i += n
            continue
        else:
            break
        fields[key >> 3] = v
    return fields


def timeline(path, *, verify=False):
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_packets",
            "-show_entries",
            "packet=pts_time,size,pos,flags",
            "-of",
            "json",
            str(path),
        ]
    )
    rows = []
    started = False
    with path.open("rb") as f:
        for packet in json.loads(probe)["packets"]:
            # Raw comparison decoders start at the first usable keyframe.
            # Tesla MP4s can also carry a final discard-only sample.
            flags = packet.get("flags", "")
            started |= "K" in flags
            if verify and (not started or "D" in flags):
                continue
            if "pts_time" not in packet:
                continue
            f.seek(int(packet["pos"]))
            d = sei(f.read(min(512, int(packet["size"]))))
            rows.append(
                [
                    float(packet["pts_time"]),
                    d.get(3, -1),
                    d.get(4, 0) * (-1 if d.get(2) == 2 else 1),
                    d.get(13, 0),
                    d.get(9, 0),
                    d.get(6, 0),
                    d.get(7, 0),
                    d.get(8, 0),
                    *([d.get(11, np.nan), d.get(12, np.nan)] if verify else []),
                ]
            )
    return np.array(sorted(rows))


def session(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    return ort.InferenceSession(
        str(ROOT / name), options, providers=["CPUExecutionProvider"]
    )


class RoadUsers:
    labels = np.array([0, 3, 2, 5, 7, 1, 3])

    def __init__(self):
        self.model = session("bdd26-int8.onnx")
        self.key = self.model.get_inputs()[0].name

    def run(self, im):
        scale = 384 / H
        w = round(W * scale)
        pad = (640 - w) // 2
        dst = np.full((384, 640, 3), 114, np.uint8)
        dst[:, pad : pad + w] = cv.resize(im, (w, 384))
        pred = self.model.run(
            None, {self.key: cv.dnn.blobFromImage(dst, 1 / 255.0, swapRB=True)}
        )[0][0].T
        cls = pred[:, 4:].argmax(axis=1)
        score = pred[np.arange(len(pred)), cls + 4]
        ok = score >= 0.18
        xy = pred[ok, :4].copy()
        score = score[ok]
        cls = cls[ok]
        xy[:, :2] -= xy[:, 2:] / 2
        xy[:, 0] -= pad
        xy /= scale
        idx = cv.dnn.NMSBoxes(xy.tolist(), score.tolist(), 0.18, 0.50)
        return [
            (int(self.labels[cls[i]]), float(score[i]), *map(float, xy[i])) for i in idx
        ]


def rectified_rear():
    rear = CAMERAS["back"]
    virtual = Camera(rear.xyz, 180, 2.5, 360)
    u, v = np.meshgrid(
        (np.arange(W) - 320) / virtual.focal, (208 - np.arange(H)) / virtual.focal
    )
    world = np.stack((u, v, np.ones_like(u)), axis=-1) @ virtual.basis
    x, y, z = np.moveaxis(world @ rear.basis.T, -1, 0)
    radius = np.hypot(x, y)
    k = np.arctan2(radius, z) / np.maximum(radius, 1e-8)
    mx = (rear.focal * x * k + 320).astype("float32")
    my = (208 - rear.focal * y * k).astype("float32")
    return virtual, mx, my


class DrivingLanes:
    cut = round(H * 270 / 590)

    def __init__(self):
        self.model = session("clrnet.onnx")
        self.key = self.model.get_inputs()[0].name
        self.rows = np.linspace(H - 1, self.cut, 72)

    def run(self, im):
        crop = cv.resize(im[self.cut :], (800, 320), interpolation=cv.INTER_LINEAR)
        preds = self.model.run(None, {self.key: cv.dnn.blobFromImage(crop, 1 / 255.0)})[
            0
        ][0]
        scores = 1 / (1 + np.exp(np.clip(preds[:, 0] - preds[:, 1], -40, 40)))
        kept = []
        for j in np.argsort(-scores):
            score = float(scores[j])
            if score < 0.48 or len(kept) >= 4:
                break
            row = preds[j]
            start = int(np.clip(np.rint(row[2] * 71), 0, 71))
            length = int(np.rint(row[5] * 71))
            stop = min(72, start + length)
            xs = row[6:]
            indices = np.arange(start, stop)
            indices = indices[(xs[indices] >= 0) & (xs[indices] <= 1)]
            if len(indices) < 8:
                continue
            if any(self.same(xs, indices, old, active) for _, old, active in kept):
                continue
            kept.append((score, xs, indices))
        return [
            (score, np.column_stack((xs[idx] * W, self.rows[idx])).tolist())
            for score, xs, idx in kept
        ]

    @staticmethod
    def same(x, i, y, j):
        common = np.intersect1d(i, j)
        return len(common) >= 6 and np.mean(abs(x[common] - y[common])) < 0.052


class Signals:
    def __init__(self):
        self.net = session("yolo11n.onnx")

    def run(self, im):
        img = cv.copyMakeBorder(
            im, 112, 112, 0, 0, cv.BORDER_CONSTANT, value=(114, 114, 114)
        )
        a = self.net.run(
            None,
            {
                self.net.get_inputs()[0].name: cv.dnn.blobFromImage(
                    img, 1 / 255.0, swapRB=True
                )
            },
        )[0][0].T
        out = []
        for label in [9, 11, 0]:
            sc = a[:, label + 4]
            ok = sc > (0.105 if label == 9 else 0.32)
            xy = a[ok, :4].copy()
            xy[:, :2] -= xy[:, 2:] / 2
            xy[:, 1] -= 112
            for j in cv.dnn.NMSBoxes(xy.tolist(), sc[ok].tolist(), 0.1, 0.45):
                out.append([label, float(sc[ok][j]), *map(float, xy[j])])
        return out


class Road:
    def __init__(self):
        self.net = session("segformer.onnx")

    def run(self, im):
        img = cv.resize(im, (576, 352))[:, :, ::-1].astype("f") / 255
        img -= np.float32([0.485, 0.456, 0.406])
        img /= np.float32([0.229, 0.224, 0.225])
        seg = self.net.run(
            None, {self.net.get_inputs()[0].name: img.transpose(2, 0, 1)[None]}
        )[0][0]
        return seg.argmax(axis=0).astype("uint8")


def camera(job):
    name, path, cache, times, offset = job
    detector = RoadUsers()
    lane = DrivingLanes() if name in ("front", "back") else None
    signals = Signals() if name == "front" else None
    road = Road() if name == "front" or "pillar" in name else None
    _, mx, my = rectified_rear()
    rows = []
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-threads",
        "3",
        "-i",
        str(path),
        "-vf",
        "fps=9,scale=640:416:flags=area",
        "-threads",
        "1",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "-",
    ]
    (cache / name).mkdir(exist_ok=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as ff:
        while buf := ff.stdout.read(W * H * 3):
            im = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            i = len(rows)
            t = np.interp((i + 0.5) / HZ, times[:, 0], times[:, 1]) + offset
            row = {"t": t, "objects": detector.run(im)}
            if i % 3 == 0:
                if lane:
                    row["lanes"] = lane.run(
                        cv.remap(im, mx, my, cv.INTER_LINEAR) if name == "back" else im
                    )
                if road:
                    cv.imwrite(str(cache / name / f"{i}.png"), road.run(im))
            if signals:
                row["signals"] = signals.run(im)
            cv.imwrite(
                str(cache / name / f"{i}.jpg"), im, [cv.IMWRITE_JPEG_QUALITY, 91]
            )
            rows.append(row)
            if i % 150 == 0:
                print(name, i, flush=True)
        if ff.wait() or not rows:
            raise RuntimeError(str(path))
    (cache / f"{name}.json").write_text(json.dumps(rows))
    print(name, "done", len(rows), flush=True)


def analyze(front, cache):
    cache.mkdir(exist_ok=True, parents=True)
    if not front.name.endswith("-front.mp4"):
        raise ValueError("Select a *-front.mp4")
    files = {k: front.with_name(front.name[:-9] + k + ".mp4") for k in CAMERAS}
    times = {k: timeline(p) for k, p in files.items() if p.exists()}
    ref = times["front"]
    if np.mean(ref[:, 1] < 0) > 0.02 or not np.any(ref[:, 3]):
        raise ValueError(
            "Need original Tesla H.264 footage with SEI sequence and heading"
        )
    np.save(cache / "motion.npy", ref)
    jobs = []
    for name, tab in times.items():
        good = tab[:, 1] >= 0
        if not good.any():
            raise ValueError("Missing SEI in " + name)
        seq = tab[good, 1]
        use = ref[:, 1] >= 0
        mapped = (
            np.interp(seq, ref[use, 1], ref[use, 0])
            + np.minimum(0, seq - ref[0, 1]) / 36
            + np.maximum(0, seq - ref[-1, 1]) / 36
        )
        tt = np.stack((tab[good, 0], mapped), axis=1)
        jobs.append((name, files[name], cache, tt, 0.0))
    (cache / "source.json").write_text(
        json.dumps({"front": str(front.resolve()), "cameras": list(times)})
    )
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(camera, jobs))
    (cache / "ready").touch()
