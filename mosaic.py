"""Validate a six-camera Tesla recording and produce a synchronized 3D comparison."""

import argparse
import base64
import contextlib
import datetime
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np

from perceive import timeline
from replay import ROOT, Screen, reconstruct, restore

ROLES = (
    "front",
    "back",
    "left_pillar",
    "right_pillar",
    "left_repeater",
    "right_repeater",
)
TITLES = (
    "Front",
    "Rear",
    "Left pillar",
    "Right pillar",
    "Left repeater",
    "Right repeater",
)
PATTERN = re.compile(
    r"(\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d)-(" + "|".join(ROLES) + r")\.mp4", re.IGNORECASE
)
FPS = 36
TW, TH = 548, 354
WIDTH, HEIGHT = 2880, 1080
SCENE_WIDTH = 1728


def event(kind, **values):
    print(json.dumps(dict(kind=kind, **values)), flush=True)


def choose(paths):
    if not paths:
        raise ValueError("Select one original Tesla MP4 or all six together.")
    files = {}
    stamp = None
    for path in paths:
        match = PATTERN.fullmatch(path.name)
        if not match:
            raise ValueError(
                f"{path.name} is not a Tesla camera filename. Keep the original names."
            )
        key, role = match.groups()
        role = role.lower()
        try:
            datetime.datetime.strptime(key, "%Y-%m-%d_%H-%M-%S")
        except ValueError:
            raise ValueError(f"Invalid recording timestamp in {path.name}.") from None
        if stamp is not None and stamp != key:
            raise ValueError(
                f"Different recording times detected. {stamp} and {key} cannot be combined."
            )
        stamp = key
        if role in files:
            raise ValueError(
                "Duplicate view. Select just one " + role.replace("_", " ") + " clip."
            )
        files[role] = path.absolute()
    if len(paths) == 1:
        for role in ROLES:
            files.setdefault(
                role, paths[0].absolute().with_name(stamp + "-" + role + ".mp4")
            )
    missing = [
        name
        for role, name in zip(ROLES, TITLES)
        if role not in files or not files[role].is_file()
    ]
    if missing:
        raise ValueError(
            "Missing views — "
            + ", ".join(missing)
            + ". Select one clip next to its five siblings, or select all six."
        )
    return stamp, {role: files[role] for role in ROLES}


def shared_window(tables):
    for key, a in tables.items():
        label = key.replace("_", " ").capitalize()
        if (
            len(a) < FPS
            or not np.isfinite(a[:, :8]).all()
            or (a[:, 1] < 0).any()
            or (np.diff(a[:, 1]) <= 0).any()
            or (np.diff(a[:, 0]) <= 0).any()
        ):
            raise ValueError(
                f"{label} has missing or invalid Tesla frame data. Use unedited recordings with embedded telemetry."
            )
        if np.max(np.diff(a[:, 1])) > 9 or np.max(np.diff(a[:, 0])) > 0.3:
            raise ValueError(
                f"{label} has a gap in its recording. Choose a continuous set."
            )
    ref = tables["front"]
    first = max(a[0, 1] for a in tables.values())
    last = min(a[-1, 1] for a in tables.values())
    lengths = [a[-1, 1] - a[0, 1] + 1 for a in tables.values()]
    span = last - first + 1
    if span < FPS or span / max(lengths) < 0.90 or max(lengths) - span > 2.2 * FPS:
        raise ValueError(
            "The six embedded frame ranges do not match. Choose original clips from the same minute."
        )
    for role, a in tables.items():
        if role == "front":
            continue
        _, ii, jj = np.intersect1d(ref[:, 1], a[:, 1], return_indices=True)
        if len(ii) < span * 0.95:
            raise ValueError(f"Too few matching frames in {role.replace('_', ' ')}.")
        x, y = ref[ii], a[jj]
        delta = x[:, 0] - y[:, 0]
        if np.percentile(abs(delta - np.median(delta)), 99) > 0.16:
            raise ValueError(
                f"Timing drift in {role.replace('_', ' ')}. Cannot synchronize it reliably."
            )
        speed = abs(x[:, 2] - y[:, 2])
        angle = abs((x[:, 3] - y[:, 3] + 180) % 360 - 180)
        bad = (speed > 2.8) | (angle > 22)
        if x.shape[1] >= 10:
            valid = np.isfinite(x[:, 8:10]).all(1) & np.isfinite(y[:, 8:10]).all(1)
            meters = 111195 * np.hypot(
                x[:, 8] - y[:, 8], (x[:, 9] - y[:, 9]) * np.cos(np.radians(x[:, 8]))
            )
            bad |= valid & (meters > 30)
        if bad.mean() > 0.12 or np.median(speed) > 1.5 or np.median(angle) > 9:
            raise ValueError(
                f"Vehicle telemetry disagrees in {role.replace('_', ' ')}. This appears to be another drive."
            )
    start, end = np.interp([first, last], ref[:, 1], ref[:, 0])
    samples = start + np.arange(math.floor((end - start) * FPS) + 1) / FPS
    return samples, np.interp(samples, ref[:, 0], ref[:, 1])


def nearest(table, seq):
    ids = table[:, 1]
    j = np.clip(np.searchsorted(ids, seq), 1, len(ids) - 1)
    return j - (seq - ids[j - 1] <= ids[j] - seq).astype(int)


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def check(paths):
    stamp, files = choose(paths)
    hashes = {}
    tables = {}
    for k, p in files.items():
        h = digest(p)
        if h in hashes.values():
            raise ValueError(
                "Two camera files contain identical video. Choose six distinct views."
            )
        hashes[k] = h
        try:
            tables[k] = timeline(p, verify=True)
        except (ValueError, KeyError, IndexError, subprocess.CalledProcessError) as exc:
            raise ValueError(
                f"Could not verify {p.name}. Use an original Tesla camera clip."
            ) from exc
    samples, seq = shared_window(tables)
    token = hashlib.sha256(json.dumps([stamp, hashes]).encode()).hexdigest()
    return stamp, files, tables, samples, seq, token, hashes


def thumbnail(path, index):
    video = cv.VideoCapture(str(path))
    try:
        video.set(cv.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = video.read()
        if not ok:
            raise ValueError("Could not decode " + path.name)
        thumb = cv.resize(frame, (360, 232), interpolation=cv.INTER_AREA)
        return base64.b64encode(
            cv.imencode(".jpg", thumb, [cv.IMWRITE_JPEG_QUALITY, 83])[1]
        ).decode()
    finally:
        video.release()


class Feed:
    """Decode in presentation order without dropping or inventing frames."""

    def __init__(self, path, stack):
        self.i = -1
        self.proc = stack.enter_context(
            subprocess.Popen(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-threads",
                    "2",
                    "-i",
                    str(path),
                    "-map",
                    "0:v:0",
                    "-an",
                    "-vf",
                    f"scale={TW}:{TH}:flags=area,settb=1/36,setpts=N",
                    "-enc_time_base",
                    "1:36",
                    "-fps_mode",
                    "passthrough",
                    "-pix_fmt",
                    "rgb24",
                    "-threads",
                    "1",
                    "-f",
                    "rawvideo",
                    "-",
                ],
                stdout=subprocess.PIPE,
            )
        )
        stack.callback(self.stop)

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.stdout.close()

    def frame(self, i):
        while self.i < i:
            buf = self.proc.stdout.read(TW * TH * 3)
            if len(buf) != TW * TH * 3:
                raise ValueError(
                    "A camera stopped decoding before the end of the shared interval."
                )
            self.current = np.frombuffer(buf, np.uint8).reshape(TH, TW, 3)
            self.i += 1
        return self.current


def progress(value, message):
    event("progress", value=value, message=message)


def compose(model, files, tables, samples, seq, dst):
    canvas = np.full((HEIGHT, WIDTH, 3), 20, np.uint8)
    renderer = Screen(*model, SCENE_WIDTH, HEIGHT, 2)
    indexes = {k: nearest(tables[k], seq) for k in ROLES}
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "6",
        "-crf",
        "17",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    with contextlib.ExitStack() as stack:
        cameras = [Feed(files[k], stack) for k in ROLES]
        enc = stack.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE))
        for frame, t in enumerate(samples):
            canvas[:, WIDTH - SCENE_WIDTH :] = renderer.frame(float(t))
            for j, (k, feed) in enumerate(zip(ROLES, cameras)):
                x = 12 + (TW + 8) * (j % 2)
                y = 3 + (TH + 6) * (j // 2)
                tile = canvas[y : y + TH, x : x + TW]
                tile[:] = feed.frame(indexes[k][frame])
                label = TITLES[j].upper()
                w = cv.getTextSize(label, cv.FONT_HERSHEY_DUPLEX, 0.57, 1)[0][0] + 24
                tile[12:46, 12 : 12 + w] = tile[12:46, 12 : 12 + w] * 0.25 + 12
                cv.putText(
                    tile,
                    label,
                    (24, 35),
                    cv.FONT_HERSHEY_DUPLEX,
                    0.57,
                    (250, 250, 250),
                    1,
                    cv.LINE_AA,
                )
            enc.stdin.write(canvas)
            if frame % 18 == 0:
                progress(
                    0.48 + 0.51 * (frame + 1) / len(samples),
                    f"Rendering  •  {frame + 1:,} of {len(samples):,} frames",
                )
        for camera in cameras:
            while camera.proc.stdout.read(1048576):
                pass
            if camera.proc.wait():
                raise ValueError("A source camera could not finish decoding.")
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError(
                "The encoder could not finish the MP4. Check free disk space."
            )


def export_set(result, out, token):
    stamp, files, tables, samples, seq, actual, hashes = result
    if token and actual != token:
        raise ValueError("The files changed after validation. Select them again.")
    if out.exists() or out.is_symlink() or out.suffix.lower() != ".mp4":
        raise ValueError("Choose a new MP4 filename. Existing files are protected.")
    if PATTERN.fullmatch(out.name):
        raise ValueError(
            "Choose an output name different from a Tesla camera filename."
        )
    with tempfile.TemporaryDirectory(prefix=".mosaic-", dir=out.parent) as directory:
        temp = Path(directory)
        known = json.loads((ROOT / "Mac" / "sources.json").read_text())
        matched = next((name for name, h in known.items() if hashes == h), None)
        if matched:
            progress(0.45, "Loading the verified 3D scene")
            model = restore(ROOT / "scenes" / (matched + ".json"))
        else:
            progress(0.06, "Analyzing all six views")
            # The destination may be an external volume without symlink support.
            with tempfile.TemporaryDirectory(prefix="DriveMosaic-") as scratch:
                stage = Path(scratch)
                for k, p in files.items():
                    (stage / (stamp + "-" + k + ".mp4")).symlink_to(p)
                model = reconstruct(
                    stage / (stamp + "-front.mp4"), stage / "cache", auto=True
                )
        progress(0.48, "Preparing the synchronized video")
        movie = temp / "video.mp4"
        compose(model, files, tables, samples, seq, movie)
        if any(digest(p) != hashes[k] for k, p in files.items()):
            raise ValueError("The recordings changed during export. Select them again.")
        # Exclusive publication prevents accidental overwrites even if a file appeared during rendering.
        try:
            os.link(movie, out)
        except FileExistsError:
            raise ValueError(
                "That destination now exists. Choose a new filename."
            ) from None
        except OSError:
            import shutil

            with out.open("xb") as dest, movie.open("rb") as src:
                shutil.copyfileobj(src, dest)
    event("complete", path=str(out))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--token")
    args = parser.parse_args()
    progress(0.02, "Checking timestamps and embedded frame data")
    result = check(args.files)
    if args.out:
        export_set(result, args.out.absolute(), args.token)
    else:
        stamp, files, tables, samples, seq, token, _ = result
        thumbs = [
            thumbnail(files[k], nearest(tables[k], seq)[len(seq) // 2]) for k in ROLES
        ]
        event(
            "ready",
            stamp=stamp,
            seconds=len(samples) / FPS,
            token=token,
            images=thumbs,
            files=[str(p) for p in files.values()],
        )


if __name__ == "__main__":
    # The app launches a dedicated process. Stop its workers and FFmpeg together.
    if os.getpgrp() != os.getpid():
        os.setpgid(0, 0)

    def cancel(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        os.killpg(os.getpgrp(), signal.SIGTERM)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:  # noqa: BLE001 - return a structured failure to the native app
        event("error", message=str(e) or type(e).__name__)
        sys.exit(1)
