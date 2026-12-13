"""Build a local 3D replay from a Tesla camera set or render an exported scene."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from roads import Map
from screen import Screen
from tracking import refine, solve
from world import Drive, read

ROOT = Path(__file__).resolve().parent
cv.setNumThreads(2)


def encode(obj):
    if isinstance(obj, np.ndarray):
        return obj.round(7).tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def export(d, r, tracks, out):
    data = {
        "version": 1,
        "drive": {
            k: getattr(d, k)
            for k in [
                "s",
                "t",
                "speed",
                "brake",
                "turn",
                "heading",
                "xy",
                "highway",
                "grid",
                "h",
            ]
        },
        "road": {k: v for k, v in vars(r).items() if k != "d"},
        "tracks": tracks,
    }
    out.write_text(
        json.dumps(data, default=encode, allow_nan=False, separators=(",", ":"))
    )


def restore(path):
    data = read(path)
    if data.get("version") != 1:
        raise ValueError("Unknown scene version")
    d = Drive.__new__(Drive)
    for k, v in data["drive"].items():
        setattr(d, k, np.asarray(v) if isinstance(v, list) else v)
    r = Map.__new__(Map)
    r.d = d
    for k, v in data["road"].items():
        if k == "lines":
            v = [(np.array(x), kind) for x, kind in v]
        elif k in ["double", "left", "right", "axis", "spacing", "offsets"]:
            v = np.array(v)
        setattr(r, k, v)
    if not hasattr(r, "divided"):
        r.divided = not r.free
    tracks = data["tracks"]
    for a in tracks:
        for k in ("t", "xy", "h", "speed"):
            a[k] = np.asarray(a[k])
    return d, r, tracks


def reconstruct(front, cache, auto=False):
    if not front.name.endswith("-front.mp4") or not front.is_file():
        raise ValueError(
            "Choose an existing original *-front.mp4 with adjacent camera files"
        )
    stamp = front.name[:-10]
    if cache is None:
        files = sorted(front.parent.glob(stamp + "-*.mp4"))
        token = hashlib.sha256(
            str(
                [(str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files]
            ).encode()
        ).hexdigest()[:12]
        cache = ROOT / ".replay-cache" / (stamp + "-" + token)
    if (cache / "ready").is_file():
        if read(cache / "source.json")["front"] != str(front.resolve()):
            raise ValueError("This cache belongs to a different recording")
    else:
        from perceive import analyze

        analyze(front, cache)
    d = Drive(cache)
    review = None if auto else read(ROOT / "survey.json").get(stamp)
    if review and "sha256" in review:
        with front.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != review["sha256"]:
                review = None
    if review and len(d.feeds) != 6:
        review = {k: v for k, v in review.items() if k not in ("links", "lane_index")}
    print(
        f"{len(d.feeds)} cameras • {d.t[-1]:.2f} seconds • {d.s[-1]:.1f} metres • "
        + ("reviewed" if review else "automatic"),
        flush=True,
    )
    r = Map(d, review)
    tracks = refine(d, r, solve(d), review)
    return d, r, tracks


def render(d, r, tracks, out, args):
    w = args.width
    h = round(w * 5 / 16) * 2
    fps = args.fps
    start = args.start
    end = (
        min(d.t[-1] + np.median(np.diff(d.t)), start + args.seconds)
        if args.seconds
        else d.t[-1] + np.median(np.diff(d.t))
    )
    if start < 0 or end <= start:
        raise ValueError("Choose a nonempty range in the recording")
    count = round((end - start) * fps)
    if count < 1:
        raise ValueError("Range shorter than one frame")
    renderer = Screen(d, r, tracks, w, h, args.ss)
    print(
        renderer.ctx.info["GL_RENDERER"],
        len(tracks),
        "tracks",
        count,
        "frames",
        flush=True,
    )
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-threads",
        "6",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-movflags",
        "+faststart",
        str(out),
    ]
    begin = time.monotonic()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(count):
            frame = renderer.frame(start + i / fps)
            proc.stdin.write(frame)
            if (i + 1) % (fps * 5) == 0:
                print(
                    f"{i + 1}/{count} • {(i + 1) / (time.monotonic() - begin):.1f} frames/s",
                    flush=True,
                )
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg encoding failed")
    print(out.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="original *-front.mp4 or exported .json scene"
    )
    parser.add_argument("-o", "--output", type=Path, default=Path("Replay.mp4"))
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--fps", type=int, default=36)
    parser.add_argument(
        "--ss", type=int, choices=[1, 2, 3], default=2, help="supersampling factor"
    )
    parser.add_argument(
        "--cache", type=Path, help="dedicated directory for a single recording set"
    )
    parser.add_argument(
        "--auto", action="store_true", help="ignore all optional reviewed annotations"
    )
    parser.add_argument(
        "--scene-only",
        action="store_true",
        help="reconstruct and export JSON without GPU rendering",
    )
    parser.add_argument(
        "--replace", action="store_true", help="replace an existing output"
    )
    args = parser.parse_args()
    src = args.input.resolve()
    out = args.output.resolve()
    if (
        out.suffix.lower() != ".mp4"
        or out == src
        or out.parent == src.parent
        and out.name.endswith(
            ("-front.mp4", "-back.mp4", "_repeater.mp4", "_pillar.mp4")
        )
    ):
        parser.error("Choose a separate .mp4 destination")
    if args.width < 320 or args.width % 2 or not 1 <= args.fps <= 120:
        parser.error("Width must be even and >=320, fps 1–120")
    scene = out.with_suffix(".json")
    if not args.replace and (
        (out.exists() and not args.scene_only)
        or (scene.exists() and src.suffix != ".json")
    ):
        parser.error("Output exists. Choose another name or use --replace.")
    out.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".json":
        if args.scene_only:
            parser.error("The input is already a scene")
        model = restore(src)
    else:
        model = reconstruct(src, args.cache, args.auto)
        export(*model, scene)
        print("Scene saved to", scene, flush=True)
    if not args.scene_only:
        render(*model, out, args)


if __name__ == "__main__":
    main()
