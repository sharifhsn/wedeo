Wedeo uses the MIT-licensed oxideav-vp8 0.2.7 source from crates.io (package SHA-256 506f2495a728488c2fee1ee54bc7f819ca934dc3246369b4100c83848f057852). The local change in src/state.rs retains segmentation features and macroblock IDs when an interframe reuses them, and resets the state on keyframes. Compare complete VP8 conformance vectors 010 and 013 from FFmpeg's 17-vector comprehensive group when updating this dependency.

The published pixel fixtures are binary data and must retain their exact bytes on checkout. From a Wedeo checkout, run the following against the pinned FFmpeg source tree, its 9.1 CLI and the public VP8 vectors.

```sh
python3 scripts/check_vp8_fate.py --wedeo "$WEDEO" --oracle "$FFMPEG" \
    --refs "$FFMPEG_SOURCE/tests/ref/fate" --samples "$VP8_SAMPLES" --receipt /tmp/vp8.json
```
