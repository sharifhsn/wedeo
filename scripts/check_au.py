"""Exercise AU encoding, file/pipe decoding, metadata and packet copy against FFmpeg."""
import argparse
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import wave


def run(*args, data=None):
    p = subprocess.run(args, capture_output=True, input=data)
    if p.returncode:
        raise RuntimeError(f"{args}: {p.stderr.decode(errors='replace')}")
    return p.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff, wd = args.oracle, args.wedeo
    tags = ["artist=Abc", "title=One=Two", "album=Example", "track=5", "genre=Test"]
    metadata = [item for tag in tags for item in ("-metadata", tag)]
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for channels in (1, 2, 6):
            src = directory / "source.wav"
            with wave.open(str(src), "wb") as w:
                w.setparams((channels, 2, 44100, 0, "NONE", "not compressed"))
                # Every signed-16 input, with distinct signal in each channel.
                w.writeframes(b"".join(struct.pack("<h", (i + ch * 1327) % 65536 - 32768)
                                       for i in range(65536) for ch in range(channels)))
            for codec in ("pcm_mulaw", "pcm_s8", "pcm_s16be", "pcm_s24be", "pcm_s32be",
                          "pcm_f32be", "pcm_f64be", "pcm_alaw"):
                ref, own, copy = (directory / name for name in ("ref.au", "own.au", "copy.au"))
                run(ff, "-v", "error", "-y", "-i", src, *metadata, "-c:a", codec, ref)
                run(wd, "ffmpeg", "-y", "-i", src, *metadata, "-c:a", codec, own)
                expected = ref.read_bytes()
                assert own.read_bytes() == expected, (channels, codec, "encode")
                run(wd, "ffmpeg", "-y", "-i", ref, "-c", "copy", copy)
                assert copy.read_bytes() == expected, (channels, codec, "copy")
                info = json.loads(run(wd, "inspect", ref, "--level", "packet", "--max-packets", "999", "--json"))
                assert {m["key"]: m["value"] for m in info["metadata"]} == dict(tag.split("=",1) for tag in tags)
                ffinfo = json.loads(run(ff.with_name("ffprobe"), "-v", "error", "-show_entries",
                                        "packet=pts,dts,duration,size,pos", "-of", "json", ref))
                assert len(info["packets"]) == len(ffinfo["packets"]) > 1
                for packet, reference in zip(info["packets"], ffinfo["packets"]):
                    assert packet["is_key"] and all(packet[k] == int(v) for k, v in reference.items())
                for incoming in (None, expected[:8] + bytes([255])*4 + expected[12:]):
                    out = directory / "decoded.wav"
                    run(wd,"ffmpeg","-y","-i", ref if incoming is None else "pipe:0","-c:a","pcm_f64le",out,data=incoming)
                    as_float = lambda path: run(ff,"-v","error","-xerror","-i",path,"-f","f64le","-")
                    assert as_float(out) == as_float(ref), (channels, codec, "decode")
        # Exercise both shell pipelines without relying on seekable standard I/O.
        streamed = run(wd, "ffmpeg", "-i", "pipe:0", "-c", "copy", "-f", "au", "pipe:1", data=expected)
        assert streamed == expected[:8] + bytes([255])*4 + expected[12:]
        native = subprocess.run([wd,"transcode","-i","-","--audio","copy","-f","au","-o","-","--json"],
                                input=streamed, capture_output=True, check=True)
        assert native.stdout == streamed and json.loads(native.stderr)["packets_written"] > 0
        # All coded bits survive AU -> WAV -> AU, including the low integer
        # bits and binary64 mantissa bits absent in the S16 source above.
        rng = random.Random(422)
        for tag, codec, raw_fmt, elem in [(4,"pcm_s24be","s32le",None), (5,"pcm_s32be","s32le",None),
                                         (6,"pcm_f32be","f32le","f"), (7,"pcm_f64be","f64le","d")]:
            if elem:
                values = [rng.uniform(-0.9,0.9) for _ in range(13021)]
                raw = struct.pack(f">{len(values)}{elem}", *values)
            else:
                raw = rng.randbytes(13021 * (3 if tag == 4 else 4))
            source = directory / "low-bits.au"
            source.write_bytes(struct.pack(">4s5I", b".snd",24,len(raw),tag,96000,1)+raw)
            wav = directory / "low-bits.wav"
            run(wd,"ffmpeg","-y","-i",source,"-c:a","pcm_"+raw_fmt,wav)
            encoded = directory / "encoded.au"
            run(wd,"ffmpeg","-y","-i",wav,"-c:a",codec,encoded)
            data = encoded.read_bytes()
            assert data[int.from_bytes(data[4:8],"big"):] == raw
        default = directory / "default.au"
        run(wd, "ffmpeg", "-i", wav, default)
        assert int.from_bytes(default.read_bytes()[12:16], "big") == 3
    print("24 AU streams matched the reference file, packets, and file/pipe PCM; 24/32-bit integer and F32/F64 source bits survived round trips")


if __name__ == "__main__":
    main()
