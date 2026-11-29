#!/usr/bin/env python3
"""Compare actual sample values, presented pictures and output clocks after PES seeks."""
import argparse
import json
import tempfile
from pathlib import Path

from check_program_stream import clocks, decoded, peak, run, sha


def main():
    parser = argparse.ArgumentParser()
    for name in ("wedeo", "ffmpeg", "ffprobe", "fixtures", "receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    fixtures = list(sorted(args.fixtures.glob("*.mpg")))
    assert len(fixtures) == 4
    rows = []
    with tempfile.TemporaryDirectory() as temporary:
        reference = Path(temporary) / "reference.mkv"
        emitted = Path(temporary) / "emitted.mkv"
        for fixture in fixtures:
            for milliseconds in (0, 60, 180, 240, 400, 620, 840):
                window = ["-y", "-ss", str(milliseconds / 1000), "-i", fixture, "-t", "0.15"]
                audio = ["-map", "0:a:0", "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1"]
                samples = run(args.ffmpeg, "-v", "error", *window, *audio)
                actual = run(args.wedeo, "ffmpeg", *window, *audio)
                delta = peak(samples, actual)
                assert delta <= (0 if "pcm_dvd" in fixture.name else 1)
                video = ["-map", "0:v:0", "-c:v", "ffv1"]
                run(args.ffmpeg, "-v", "error", *window, *video, reference)
                run(args.wedeo, "ffmpeg", *window, *video, emitted)
                timing = clocks(args.ffprobe, emitted)
                # FFmpeg can produce a header-only Matroska its own probe cannot
                # open after a seek to an undecodable GOP. Confirm empty output
                # via its encoder packet report, never by swallowing a probe error.
                if not timing:
                    packets = run(args.ffmpeg, "-v", "error", *window, *video,
                                  "-f", "framecrc", "pipe:1").splitlines()
                    assert packets and not any(p and not p.startswith(b"#") for p in packets)
                    picture_hash = None
                else:
                    expected = clocks(args.ffprobe, reference)
                    assert timing == expected, (fixture, milliseconds, timing, expected)
                    pictures = decoded(args.ffmpeg, emitted)
                    assert pictures and pictures == decoded(args.ffmpeg, reference)
                    picture_hash = sha(pictures)
                rows.append(dict(file=fixture.name, milliseconds=milliseconds,
                                 audio_frames=len(actual) // 4, peak_error_s16=delta,
                                 pictures=len(timing), timestamps=timing, picture_sha256=picture_hash))
    args.receipt.write_text(json.dumps(dict(cases=rows), indent=2) + "\n")
    print(f"{len(rows)} matched audio and video seeks")


if __name__ == "__main__":
    main()
