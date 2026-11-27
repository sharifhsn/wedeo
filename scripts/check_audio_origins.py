"""Compare audio origins, track offsets and complete remux/decode output through the CLI."""
import argparse
import json
from pathlib import Path
import struct
import tempfile
import wave

from check_ac3 import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]
    probe = args.oracle.with_name("ffprobe")

    def geometry(exe, path):
        args = ["-show_format", "-show_streams", "-of", "json", path]
        doc = json.loads(run(*exe, "-v", "error", *args))
        return doc["format"]["start_time"], [(s["time_base"], s["start_pts"]) for s in doc["streams"]]

    def presentation(path):
        doc = json.loads(run(probe, "-v", "error", "-show_data_hash", "sha256", "-show_entries",
                             "stream=index,start_pts,time_base,duration_ts:packet=stream_index,pts,dts,duration,data_hash",
                             "-of", "json", path))
        return [(stream, [p for p in doc["packets"] if p["stream_index"] == i],
                 run(*ff, "-xerror", "-i", path, "-map", f"0:{i}", "-f", "s16le", "-"))
                for i, stream in enumerate(doc["streams"])]

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        inputs = []
        for i, frames in enumerate((8631, 7211)):
            wav = root / f"{i}.wav"
            with wave.open(str(wav), "wb") as out:
                out.setparams((1, 2, 48000, frames, "NONE", "not compressed"))
                out.writeframes(b"".join(struct.pack("<h", (n * (13+i)) % 21113 - 10000) for n in range(frames)))
            inputs += ["-i", wav]
        left, right = "[0:a]asetpts=PTS+0.112/TB[l]", "[1:a]asetpts=PTS+0.037/TB[r]"
        generated = {}
        for fmt, codec in [("matroska", "pcm_s16le"), ("matroska", "aac"), ("mp4", "flac"),
                           ("matroska", "libopus"), ("mp4", "libopus")]:
            src = root / f"{codec}.{fmt}"
            run(*ff, *inputs, "-filter_complex", left + ";" + right, "-map", "[l]", "-map", "[r]",
                "-c:a", codec, *(["-movflags", "+faststart"] if fmt == "mp4" else []), "-f", fmt, src)
            generated[codec] = src
            assert geometry([args.wedeo, "ffprobe"], src) == geometry([probe], src), src
            cases = [
                ([], "copy", False), (["-copyts"], "copy", True),
                (["-copyts", "-start_at_zero"], "copy", False), (["-itsoffset", "23ms"], "copy", False),
                (["-itsoffset", "-13ms"], "copy", True), ([], "pcm_s16le", True),
            ]
            if codec == "libopus":
                cases = [(flags, "pcm_s16le", pipe) for flags in ([], ["-copyts"]) for pipe in (False, True)]
            for flags, output, stdin in cases:
                opts = [*flags, "-i", "pipe:0" if stdin else src, "-map", "0:a", "-c:a", output]
                results = []
                for exe, name in [(ff, "ref"), (wd, "wedeo")]:
                    dest = root / (name + ".mp4")
                    run(*exe, *opts, dest, data=src.read_bytes() if stdin else None)
                    results.append(presentation(dest))
                ref, actual = results
                assert len(ref) == len(actual) == 2
                for i, ((rs, rp, rb), (ws, wp, wb)) in enumerate(zip(ref, actual)):
                    case = fmt, codec, flags, output, i
                    assert rs == ws and len(rb) == len(wb) and any(rb), case
                    if codec not in ("aac", "libopus") or output == "copy":
                        assert rb == wb and rp == wp, case
                    else:
                        assert [(p["pts"], p["dts"], p["duration"]) for p in rp] == [
                            (p["pts"], p["dts"], p["duration"]) for p in wp], case
                        assert max(abs(a-b) for (a,), (b,) in zip(struct.iter_unpack("<h", rb),
                                                                   struct.iter_unpack("<h", wb))) <= 1, case
        # Each source has its own offset. Exercise file and stdin in the same stream-copy graph.
        options = ["-itsoffset", "13ms", "-i", "pipe:0", "-itsoffset", "27ms", "-i", generated["aac"],
                   "-map", "1:a:0", "-map", "0:a:1", "-c:a", "copy"]
        outputs = []
        for exe, name in [(ff, "ref"), (wd, "wedeo")]:
            dest = root / (name + ".mp4")
            run(*exe, *options, dest, data=generated["pcm_s16le"].read_bytes())
            outputs.append(presentation(dest))
        assert outputs[0] == outputs[1], "multi-input offsets and mapping"
    print("Audio origin, copyts, start_at_zero, signed per-file offsets, reverse track order and stdin passed.")


if __name__ == "__main__":
    main()
