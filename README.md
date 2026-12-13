# Drive Mosaic

Open **Drive Mosaic.app** with the **Replay** folder beside it. Select one original Tesla camera MP4 to find its siblings, or select all six clips. Click **Export MP4** after validation.

The package includes the signed local Apple Silicon app, Swift and Python source, pinned dependency list, ONNX weights, and the replay scenes used for the two reviewed recordings. It uses FFmpeg and ffprobe. On first launch, uv can install the Python 3.12 environment inside Replay. On a fresh Mac, install FFmpeg and uv with Homebrew.

To rebuild the app with Xcode installed, run `./Replay/Mac/build.sh` from this directory. To run the Python checks after setup, use `cd Replay && .venv/bin/python -B -m unittest test_mosaic test_replay`.

The original footage and rendered exports are outside this package. Use the original Tesla H.264 files with embedded telemetry for new exports. See [model provenance](Replay/README.md#models-and-provenance) before redistributing the weights.
