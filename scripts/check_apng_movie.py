#!/usr/bin/env python3
"""Compare animated PNG pixels, packet clocks, disposal, seeks, copy and native encoding."""
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

FATE = {
    "clock.png": "apng-clock", "o_sample.png": "apng-osample",
    "apng_out_of_order_frames.png": "apng-dispose-previous", "015.png": "apng-dispose-background",
    "alogo.png": "apng-dispose-background2", **{f"apng-small-bpp-{n}bit.png": f"apng-small-bpp-{n}bit" for n in (1, 2, 4)},
}


def run(cmd, data=None):
    p = subprocess.run(cmd, input=data, capture_output=True, timeout=90)
    if p.returncode:
        raise RuntimeError(f"{cmd}: {p.stderr.decode(errors='replace')[-400:]}")
    return p.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_chunks(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    at = 8
    while at < len(data):
        n, kind = struct.unpack_from(">I4s", data, at)
        end = at + 8 + n
        assert end + 4 <= len(data)
        assert zlib.crc32(data[at+4:end]) == struct.unpack_from(">I", data, end)[0]
        yield kind, data[at+8:end]
        at = end + 4


def animation_header(wire):
    chunks = list(read_chunks(wire))
    declared = next(struct.unpack(">II", data) for kind, data in chunks if kind == b"acTL")
    poster = bytearray()
    for kind, data in chunks:
        if kind == b"fcTL":
            break
        if kind == b"IDAT":
            poster.extend(data)
    return declared, bytes(poster)


def packets(cmd, source, data=None):
    result = json.loads(run([*cmd, "-show_packets", "-show_data_hash", "sha256", "-of", "json", source], data))
    return [(p["pts"], p["dts"], int(p["duration"]), int(p["pos"]), int(p["size"]), p["flags"], p["data_hash"])
            for p in result["packets"]]


def check(args, file, folder):
    ff = [args.oracle, "-v", "error", "-xerror", "-threads", "1"]
    fp = [args.oracle.with_name("ffprobe"), "-v", "error"]
    wd = [args.wedeo, "ffmpeg"]
    wire = file.read_bytes()
    (count, plays), poster = animation_header(wire)
    width, height, depth = struct.unpack_from(">IIB", wire, 16)
    fmt = "rgba64le" if depth == 16 else "rgba"
    raw = ["-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", fmt, "-f", "rawvideo", "pipe:1"]
    source_pixels = run([*ff, "-i", file, *raw])
    size = width * height * (8 if depth == 16 else 4)
    assert len(source_pixels) == count * size
    src_packets = packets(fp, file)
    assert len(src_packets) == count
    row = dict(file=file.name, source_sha256=sha(wire), pictures=count, plays=plays, pixel_format=fmt,
               visible_sha256=sha(source_pixels), packets=src_packets, reads=[], exports=[], seeks=[])
    if name := FATE.get(file.name):
        ref = (args.refs / name).read_bytes()
        checks = [l.split(",") for l in ref.decode().splitlines() if l and not l.startswith("#")]
        assert len(checks) == count
        for i, fields in enumerate(checks):
            assert int(fields[-2]) == size and zlib.adler32(source_pixels[i*size:(i+1)*size], 0) == int(fields[-1], 16)
        row["published_checks"] = count
        row["reference_sha256"] = sha(ref)

    for pipe in (False, True):
        src, data = ("pipe:0", wire) if pipe else (file, None)
        assert run([*wd, "-i", src, *raw], data) == source_pixels, (file, pipe, "raw pixels")
        proof = json.loads(run([args.wedeo, "inspect", "--verify", "--picture-hash", "--json", src], data))
        video = proof["decoded_tracks"][0]
        assert proof["verified"] and video["codec"] == "apng" and video["video_pictures"] == count
        assert video["picture_sha256"] == sha(source_pixels)
        assert packets([args.wedeo, "ffprobe"], src, data) == src_packets, (file, pipe, "packets")
        row["reads"].append(dict(stdin=pipe, pictures=count, verified=True))

    # Force an independently readable lossless archive and compare every presentation time.
    archive = folder / "archive.mkv"
    archive_fmt = "gbrap16le" if depth == 16 else "bgra"
    run([*wd, "-y", "-i", file, "-map", "0:v", "-pix_fmt", archive_fmt, "-fps_mode", "passthrough", "-c:v", "ffv1", archive])
    assert run([*ff, "-i", archive, *raw]) == source_pixels, (file, "archive pixels")
    pts = json.loads(run([*fp, "-show_entries", "frame=pts_time", "-of", "json", archive]))["frames"]
    assert len(pts) == count and all(abs(float(a["pts_time"]) - t[0]/100000) <= 0.000501 for a,t in zip(pts,src_packets))
    row["archive_pts"] = [a["pts_time"] for a in pts]

    for i in sorted({0, count//2, max(0, count-2)}):
        offset = f"{(src_packets[i][0]+src_packets[i][2]//3)/100000:.5f}"
        opts = ["-ss", offset, "-i", file, "-frames:v", "2", *raw]
        # Decode through the cut for the reference: a key-flagged full-canvas OVER
        # frame can still require pixels from before the demuxer's seek position.
        expected = run([*ff, "-i", file, "-ss", offset, "-frames:v", "2", *raw])
        fast_seek = run([*ff, *opts])
        assert run([*wd, *opts]) == expected, (file, "seek", offset)
        row["seeks"].append(dict(time=offset, bytes=len(expected), sha256=sha(expected),
                                 ffmpeg_input_seek_exact=fast_seek == expected, ffmpeg_input_seek_bytes=len(fast_seek),
                                 ffmpeg_input_seek_sha256=sha(fast_seek)))

    for codec in ("copy", "apng"):
        encode = ["-map", "0:v", "-fps_mode", "passthrough", "-c:v", codec]
        if codec == "apng":
            encode += ["-plays", "7", "-final_delay", "2/5"]
        for pipe in (False, True):
            output = folder / "wedeo.apng"
            src, data = ("pipe:0", wire) if pipe else (file, None)
            result = run([*wd, "-y", "-i", src, *encode, "-f", "apng", "pipe:1" if pipe else output], data)
            if pipe:
                output.write_bytes(result)
            info, new_poster = animation_header(output.read_bytes())
            assert info == (count, plays if codec == "copy" else 7), (file, info, codec)
            assert run([*ff, "-i", output, *raw]) == source_pixels, (file, pipe, codec, "readback")
            dst_packets = packets(fp, output)
            if codec == "copy":
                assert new_poster == poster
                assert [r[:3] + r[4:] for r in dst_packets] == [r[:3] + r[4:] for r in src_packets], (file, "copy payloads or timeline")
            else:
                expected = [r[:3] for r in src_packets]
                expected[-1] = (*expected[-1][:2], 40_000)
                assert [r[:3] for r in dst_packets] == expected, (file, "encoder clock")
            row["exports"].append(dict(codec=codec, pipe=pipe, bytes=output.stat().st_size,
                                       sha256=sha(output.read_bytes()), pictures=count, plays=info[1]))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("wedeo", "oracle", "refs", "receipt"):
        p.add_argument("--"+f, type=Path, required=True)
    p.add_argument("files", type=Path, nargs="+")
    args = p.parse_args()
    cases = []
    with tempfile.TemporaryDirectory() as temp:
        for f in args.files:
            cases.append(check(args, f, Path(temp)))
            print(f.name, cases[-1]["pictures"], "pictures", flush=True)
    args.receipt.write_text(json.dumps(dict(binary=sha(args.wedeo.read_bytes()), oracle=sha(args.oracle.read_bytes()), cases=cases), indent=2)+"\n")


if __name__ == "__main__":
    main()
