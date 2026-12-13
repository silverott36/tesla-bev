# Model 3 · 3D dashcam replay

This offline renderer turns an original Tesla camera set into a time-indexed 3D scene and an H.264 video. It uses the light-mode driving illustration on [page 161 of the Model 3 manual](https://static.nhtsa.gov/odi/tsbs/2024/MC-10253676-9999.pdf#page=162) as its visual reference. The red sedan, other road users, signals, road mesh and shaders are independently modeled. The blue ribbon traces the driver's recorded route. Its brighter portion is a visual cue derived from speed and estimated headway.

The footage contains no recording of the car's internal world model, planned trajectory or native screen. Treat every position, signal, road boundary and identity as an estimate. Use for offline visualization only.

## Drive Mosaic for Mac

Double-click **Drive Mosaic.app** in the parent folder. Keep the Replay folder beside it. The small native app uses this folder's Python engine, model weights and prepared environment.

1. Choose one original camera MP4 to find its siblings, or drop the six original MP4s together. Keep Tesla's original timestamp and camera suffixes. Process one recording timestamp at a time.
2. Review all six labeled previews and the shared duration. Click **Export MP4…** and choose a new file. Existing files are protected. Use **Cancel** to stop an export.
3. Click **Play Video** or **Show in Finder**. The silent 2880 × 1080, 36 fps output pairs front/rear, left/right pillars and left/right repeaters on the left with the rendered drive on the right. [See the full city sample](../Six%20Camera%20Replay.mp4).

All processing stays on the Mac. The app compares filename timestamps, the six distinct camera roles, SHA-256 hashes, usable frame sequences, timing drift, motion and available GPS data. It rechecks file identity at export and uses only the shared interval. It rejects missing telemetry, substantial gaps, and partial sets. Normal sensor timing differences are tolerated. The previews let you catch swapped camera labels, which telemetry alone cannot establish.

The two reviewed scenes are reused only when all six source hashes match. New recordings run automatic reconstruction from scratch and may take several minutes. The MP4 includes unredacted camera footage. The app can request macOS file access when first opened. For development, run `Mac/build.sh` from this directory with Xcode installed. The GUI worker is `mosaic.py`. Run the full test suite with `../../work/env/bin/python -B -m unittest test_mosaic test_replay`.

## Play the results

Open any MP4 in the parent folder. All three scene-only videos are 1920 × 1200 at 36 fps. The comparison puts the front recording on the left and the render on the right and includes unredacted source footage.

| File | Input timestamp | What to look for |
| --- | --- | --- |
| [City](../City.mp4) | 2026-06-14 14-38-29 | Parked cars, a pedestrian on the far corner around 23 s, an SUV pulling up to the left around 30 s, through signals turning green around 39 s. |
| [Freeway](../Freeway.mp4) | 2026-06-16 09-38-58 | A lane change, the SUV ahead and passes of a pickup, box truck and van. The bicycle rack obscures most of the rear image. |
| [Four-camera test](../FourCamera.mp4) | 2026-06-16 18-30-52 | First 12 seconds with only the front, rear and two repeaters. Automatic processing with no reviewed annotations. |
| [Comparison](../Comparison.mp4) | City, then freeway | The freeway starts just before 1 min. The front view is cropped slightly vertically to match the render. |

## Run on this Mac

The launcher uses the prepared local environment. No weights need to download.

```sh
cd "/Users/maxweltchek/Documents/Codex/2026-12-12/build-a-complete-computer-vision-system-2/outputs/Replay"
./replay scenes/City.json --start 36 --seconds 8 -o Signal.mp4
```

For a new reconstruction, supply the original front video. The launcher locates sibling cameras by timestamp. This example uses another recording from the supplied folder.

```sh
./replay "/Users/maxweltchek/Documents/dashcamStuffTestVideos/2026-06-16_18-38-15/2026-06-16_18-30-52-front.mp4" -o Drive.mp4
```

The second command writes **Drive.mp4** and **Drive.json** in the current directory. Open the MP4 in QuickTime. Ctrl-C stops a run. Use a fresh output name or pass `--replace` for your own generated results. The first pass can take several minutes. Perception runs on the entire timestamp even when a shorter render range is selected. Its local cache includes decoded camera images and can take a few hundred MB per minute. JSON files contain local metric coordinates, tracks, motion, markings and signals. They exclude source frames and absolute GPS coordinates.

| Option | Effect |
| --- | --- |
| `--auto` | Ignore the two sample-specific sets of reviewed annotations. This is already the behavior for unrelated recordings. |
| `--scene-only` | Save the reconstructed JSON and skip OpenGL and video encoding. |
| `--start 12 --seconds 5` | Render a five-second section beginning at 12 s. |
| `--width 1280 --ss 1 --fps 24` | Make a smaller, faster preview. The defaults use 2× supersampling along both axes. |
| `--cache PATH` | Reuse a dedicated cache folder. Use one folder per recording and camera combination. Automatic cache keys include source sizes and modification times. |

If moved to another Mac, keep the whole Replay directory together. The launcher uses zsh, uv, Python 3.12, FFmpeg with libx264, ffprobe and an OpenGL 3.3-capable desktop session. When the prepared environment is unavailable, it uses uv to install the pinned packages in .venv. For manual setup, run these commands in Replay with Python 3.12 and FFmpeg installed.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B replay.py scenes/Freeway.json -o Preview.mp4
```

## How it works

1. **Time and motion.** FFprobe supplies MP4 packet offsets and presentation times. The parser reads the Tesla H.264 SEI payload using [Tesla's telemetry schema](https://github.com/teslamotors/dashcam/blob/master/dashcam.proto). Frame sequence numbers align each stream to the front timeline. Speed and unwrapped heading integrate into a local trajectory.
2. **Perception.** Road-user inference runs at 9 Hz on each feed. The forward view also has a signal and person detector. A 3 Hz pass estimates lane curves and segments pavement. The rear lens uses a fisheye projection. The pipeline uses the actual presentation timeline to handle missing sequence numbers.
3. **Map and tracks.** Ground-plane projection combines image position and likely object size. The tracker matches detections using motion, overlap and class. It smooths trajectories offline and consolidates parked observations. The road estimator accumulates evidence along the drive, fits a lane pattern and curbs, and groups signal heads by approach. Color votes over neighboring frames stabilize lamp changes.
4. **Rendering.** ModernGL draws mesh surfaces and vehicle components with a depth buffer, studio lighting, glass, contact shadows and distance fading. The projection raises distant geometry for the elevated display perspective. FFmpeg encodes silent H.264 in a standard MP4 container.

The included [survey file](survey.json) documents where the two long samples were refined against the recordings. City uses reviewed intersection extents, curb anchors and signal-head locations. Freeway uses reviewed lane count, diamond locations, vehicle categories, lane assignments and cross-camera identity links. The links refer to detections from the supplied six-camera set. Lamp transitions and object trajectories come from the inputs. Front-file hashes protect against applying these annotations to unrelated videos with matching names. Re-rendering the supplied JSON scenes is the most repeatable route.

## Validation and limits

Eight tests cover metadata parsing, camera projection round trips, four inference networks, mesh integrity, scene timing, the city stop and signal change, the four-feed road layout and the freeway handoff. Run them here with `../../work/env/bin/python -B -m unittest -v test_replay`, or substitute the Python executable from the manual setup. The tests verify implementation consistency. There is no labeled 3D ground truth or matching screen recording for measuring absolute scene error.

- The tested input is original H.264 Tesla footage with the BBBi telemetry marker, common sequence numbers and heading. Edited, older, metadata-free and HEVC variants are unsupported. One timestamp is processed per run. Keep the original camera suffixes.
- Camera positions, lens parameters, road elevation and dimensions are estimated. The system fits a locally flat road ribbon. It infers road topology and fills missing paint from typical road patterns. It can misread forks, sharp turns, hills, wide intersections, dual carriageways and parking areas.
- Small, partially visible or occluded road users may be missed, duplicated or misplaced. The model can change identities between views. Parked and turning behavior is especially uncertain. Neither the camera gap nor the obstructed rear view can be reconstructed with certainty.
- The view uses stylized model families, estimated signal heights and procedural lane markings. It does not recover exact vehicle makes, the original FSD path, or a pixel-identical display.

## Models and provenance

The included ONNX files run locally. [SHA-256 checksums](models/SHA256SUMS) identify the exact copies. Three models and some camera and network adapters were reused from an earlier local dashcam experiment. The Cityscapes model was added for this reconstruction. Consult the respective authors' distribution and dataset terms before sharing the package.

- [YOLO26n-BDD7](https://github.com/lochuan/yolo26n-bdd100k) detects vehicles and vulnerable road users. See the [included model notes](models/bdd26-readme.md).
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) supplies the second detector.
- [CLRNet](https://github.com/Turoad/CLRNet) supplies lane proposals. The local ONNX export's exact upstream revision is unknown.
- [SegFormer B0 Cityscapes](https://huggingface.co/Xenova/segformer-b0-finetuned-cityscapes-1024-1024/tree/main/onnx) separates pavement, sidewalks and surrounding surfaces.
