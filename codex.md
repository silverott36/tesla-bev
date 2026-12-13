# Replay maintenance

Read README.md for supported input, launch commands, model provenance and the distinction between reviewed and automatic runs. Read survey.json before changing data association. Its reviewed freeway links depend on deterministic observation order and camera selection. Recheck them against source frames when modifying the detector or tracker. Use --auto to disable the review layer.

- perceive.py owns camera decoding, sequence alignment and inference. world.py integrates motion and accumulates image evidence. Invalidate the per-drive cache after changing either model inputs or calibration.
- roads.py and tracking.py recover the road and actors. Position is in metres, heading clockwise in radians from the initial forward axis. mesh.py, scenery.py and screen.py operate on the exported scene through replay.py.
- scenes contains local-coordinate JSON replays. Use these to iterate on the renderer without the original recordings. Regenerate scenes after changing reconstruction.
- Run python -B -m unittest -v test_replay in the configured environment. Rendering on the test Mac needs an offscreen OpenGL context with GPU access.

Drive Mosaic.app is built by Mac/build.sh. Mac/launch runs mosaic.py for preview validation and export. Keep Mac/sources.json separate from scene files. It hashes all six inputs before allowing scene reuse. Camera decoders exclude pre-keyframe and discard-only packets via timeline(verify=True). Test both test_mosaic and test_replay after changes.
