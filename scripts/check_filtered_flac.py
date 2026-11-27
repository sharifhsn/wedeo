"""Compare FLAC headers, clocks and complete decoded audio after filtering."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import wave

from check_flac import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]
    probe = args.oracle.with_name("ffprobe")

    def inspect(path, index=0):
        doc = json.loads(run(probe, "-v", "error", "-select_streams", f"a:{index}", "-show_data",
                             "-show_entries", "stream=extradata,bits_per_raw_sample,time_base,start_pts,duration_ts:"
                             "packet=pts,dts,duration", "-of", "json", path))
        track = doc["streams"][0]
        sizes = track.pop("extradata").strip().splitlines()[0].split(": ")[1].split()[:2]
        return [int(x, 16) for x in sizes], track, doc["packets"]

    def decode(path, index=0, fmt="s32le"):
        return run(*ff, "-xerror", "-err_detect", "crccheck+explode", "-i", path,
                   "-map", f"0:a:{index}", "-f", fmt, "-")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wav = root / "signal.wav"
        data = random.Random(453).randbytes(20037 * 2)
        with wave.open(str(wav), "wb") as f:
            f.setparams((1, 2, 48000, 20037, "NONE", ""))
            f.writeframes(data)
        source_flac = root / "signal.flac"
        run(*ff, "-i", wav, "-c:a", "flac", source_flac)
        expected, output = root / "reference.mp4", root / "output.mp4"
        checks = 0
        for codec, fmt in [("pcm_s16le", "wav"), ("flac", "flac"), ("aac", "mp4"), ("libopus", "matroska")]:
            source = wav if fmt == "wav" else source_flac if fmt == "flac" else root / ("input." + fmt)
            if codec in ("aac", "libopus"):
                run(*ff, "-i", wav, "-c:a", codec, "-f", fmt,
                    *(["-movflags", "+faststart"] if fmt == "mp4" else []), source)
            for opts in [[], ["-af", "atrim=start_sample=113"], ["-af", "volume=0.5"],
                         ["-ar", "16000"], ["-frame_size", "256"]]:
                run(*ff, "-i", source, *opts, "-c:a", "flac", expected)
                ref = inspect(expected)
                raw = decode(expected)
                if opts == ["-af", "atrim=start_sample=113"] and codec in ("pcm_s16le", "flac"):
                    assert ref[0] == [3983, 3983] and decode(expected, fmt="s16le") == data[226:]
                for pipe in (False, True):
                    run(*wd, "-i", "pipe:0" if pipe else source, *opts, "-c:a", "flac", output,
                        data=source.read_bytes() if pipe else None)
                    assert inspect(output) == ref, (codec, opts, pipe, inspect(output)[:2], ref[:2])
                    pcm = decode(output)
                    assert len(pcm) == len(raw)
                    if codec in ("pcm_s16le", "flac"):
                        assert pcm == raw, (codec, opts, pipe)
                    else:
                        # Independent lossy decoders can round differently. Check every sample.
                        lhs = decode(expected, fmt="s16le")
                        rhs = decode(output, fmt="s16le")
                        assert max(abs(x-y) for (x,), (y,) in zip(struct.iter_unpack("<h", lhs),
                                                                    struct.iter_unpack("<h", rhs))) <= 2
                    checks += 1

        # Two independently sized streams must agree with their initial headers
        # on a pipe. Re-open the resulting bytes with two independent readers.
        for ext in ("mp4", "matroska"):
            options = ["-i", wav, "-i", source_flac, "-map", "0:a", "-map", "1:a",
                       "-filter:a:0", "atrim=start_sample=113,asetpts=PTS-STARTPTS",
                       "-frame_size:a:1", "257", "-c:a", "flac", "-f", ext]
            out = root / ("stream." + ext)
            out.write_bytes(run(*wd, *options, "pipe:1"))
            for i, (size, samples) in enumerate([(3983, data[226:]), (257, data)]):
                assert inspect(out, i)[0] == [size, size], (ext, i, inspect(out,i)[0])
                assert decode(out,i,"s16le") == samples
                proof = json.loads(run(args.wedeo, "inspect", "--decoded-proof", "--json", out))["decoded_tracks"][i]
                assert proof["audio_sample_frames"] == len(samples)//2
                assert proof["pcm_sha256"] == hashlib.sha256(decode(out,i)).hexdigest()
            checks += 2
        # The native raw writer must know the encoded block size before emitting STREAMINFO.
        out = root / "piped.flac"
        out.write_bytes(run(*wd, "-i", wav, "-af", "atrim=start_sample=113", "-c:a", "flac",
                            "-f", "flac", "pipe:1"))
        assert inspect(out)[0] == [3983, 3983] and decode(out, fmt="s16le") == data[226:]
        # Native prediction handles rates above flacenc's 96 kHz ceiling.
        for rate in (96000, 192000):
            original = root / "high.wav"
            run(*ff, "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0", original, data=data)
            run(*ff, "-i", original, "-c:a", "flac", expected)
            run(*wd, "-i", original, "-c:a", "flac", output)
            assert inspect(expected) == inspect(output) and decode(output, fmt="s16le") == data
            checks += 1
        # Copied high-entropy 7.1 frames also need to remain readable by the
        # raw FLAC demuxer after leaving the indexed MP4 container.
        dense = random.Random(192).randbytes(18037 * 8 * 3)
        original = root / "wide.wav"
        run("ffmpeg", "-v", "error", "-y", "-f", "s24le", "-ar", "192000", "-ch_layout", "7.1",
            "-i", "pipe:0", "-c:a", "pcm_s24le", original, data=dense)
        run(*wd, "-i", original, "-c:a", "flac", output)
        run(*wd, "-i", output, "-c:a", "copy", out)
        assert decode(output, fmt="s24le") == decode(out, fmt="s24le") == dense
        checks += 1
        # Casts must be observable in every decoded word. The native
        # command preserves a full-width master; the shim follows ffmpeg.
        original = root / "full-width.wav"
        wide_pcm = random.Random(730).randbytes(20137 * 2 * 4)
        with wave.open(str(original), "wb") as f:
            f.setparams((2, 4, 48000, 20137, "NONE", ""))
            f.writeframes(wide_pcm)
        run(args.wedeo, "transcode", "-y", "-i", original, "--audio", "flac", "-o", output)
        assert decode(output) == wide_pcm
        for opts, bits in [([], 24), (["-sample_fmt", "s16"], 16),
                           (["-strict", "strict", "-sample_fmt", "s16"], 16),
                           (["-sample_fmt", "s32", "-bits_per_raw_sample", "24"], 24),
                           (["-sample_fmt", "s32", "-strict", "experimental", "-bits_per_raw_sample", "32"], 32)]:
            for program, dest in [(ff, expected), (wd, output)]:
                run(*program, "-i", original, "-c:a", "flac", *opts, dest)
            assert int(inspect(output)[1]["bits_per_raw_sample"]) == bits
            assert decode(expected) == decode(output)
            checks += 1
        opts = ["-i", original, "-map", "0:a", "-map", "0:a", "-c:a", "flac", "-sample_fmt:a:0", "s16",
                "-strict:a:1", "experimental", "-bits_per_raw_sample:a:1", "32"]
        for program, dest in [(ff, expected), (wd, output)]:
            run(*program, *opts, dest)
        assert [int(inspect(output, i)[1]["bits_per_raw_sample"]) for i in range(2)] == [16, 32]
        assert decode(output, 0) == decode(expected, 0) and decode(output, 1) == decode(expected, 1) == wide_pcm
        checks += 2
        for program in (ff, wd):
            failed = subprocess.run([*program, "-i", original, "-c:a", "flac", "-sample_fmt", "s16p", output],
                                    capture_output=True, timeout=10)
            assert failed.returncode
        # A metadata-only labelled graph retains decoder precision. A gain
        # stage negotiates the encoder's precision from its processed samples.
        pcm24 = root / "pcm24.flac"
        run(*ff, "-i", original, "-c:a", "flac", pcm24)
        for source in (source_flac, pcm24):
            for graph in ("anull", "atrim=start_sample=7", "volume=0.5"):
                opts = ["-i", source, "-filter_complex", f"[0:a]{graph}[a]", "-map", "[a]",
                        "-strict", "experimental", "-c:a", "flac"]
                selected = root / "selected.mp4"
                run(*ff, *opts, expected)
                run(*wd, *opts, selected)
                assert inspect(expected) == inspect(selected) and decode(expected) == decode(selected)
                checks += 1
        for size in ("-1", "15", "65536", "abc"):
            failed = subprocess.run([*wd, "-i", wav, "-frame_size", size, "-c:a", "flac", output],
                                    capture_output=True, timeout=10)
            assert failed.returncode and b"frame_size" in failed.stderr
        print(f"{checks + 1} filtered FLAC file/pipe cases and four invalid frame-size controls passed.")


if __name__ == "__main__":
    main()
