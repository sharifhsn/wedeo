"""Compare actual first-fragment indexes and per-track trun membership with movenc."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from check_ac3 import run
from check_alac import source


def boxes(wire):
    pos = 0
    while pos < len(wire):
        size = int.from_bytes(wire[pos:pos+4], "big")
        assert 8 <= size <= len(wire)-pos
        yield wire[pos+4:pos+8], wire[pos+8:pos+size]
        pos += size


def groups(wire):
    result = []
    for kind, box in boxes(wire):
        if kind != b"moof":
            continue
        tracks = []
        for sub, traf in boxes(box):
            if sub == b"traf":
                table = dict(boxes(traf))
                tracks.append((int.from_bytes(table[b"tfhd"][4:8], "big"),
                               int.from_bytes(table[b"trun"][4:8], "big")))
        result.append(tracks)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-y"]
    fp = args.oracle.with_name("ffprobe")
    wd = [args.wedeo, "ffmpeg", "-y"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wav, audio, output = [root / f for f in ("in.wav", "in.mp4", "out.mp4")]
        source(wav, 16, 3, 144137, 48000)
        run(*ff, "-i", wav, "-c:a", "aac", "-b:a", "192k", audio)
        video = Path(__file__).resolve().parents[1] / "web/samples/h264_aac_320x240.mp4"
        for src in (audio, video):
            def hashes(path):
                p = json.loads(run(fp, "-v", "error", "-ignore_editlist", "1", "-show_packets",
                                   "-show_data_hash", "sha256", "-of", "json", path))["packets"]
                return [[v["data_hash"] for v in p if v["stream_index"] == i]
                        for i in sorted({v["stream_index"] for v in p})]
            physical = hashes(src)
            for opts in (["-frag_duration", "100000"], ["-frag_size", "4Ki"],
                         ["-frag_size", "2048", "-min_frag_duration", "150000"],
                         ["-movflags", "+frag_every_frame"]):
                outputs = []
                for tool in (ff, wd):
                    wire = run(*tool, "-i", src, "-map", "0", "-c", "copy", "-movflags",
                               "+empty_moov+default_base_moof", *opts, "-f", "mp4", "pipe:1")
                    output.write_bytes(wire)
                    assert hashes(output) == physical
                    outputs.append(groups(wire))
                assert len(outputs[1]) > 1 and outputs[0] == outputs[1], (src, opts)

            # The last DTS-ordered read can finish inside an earlier track's
            # payload. Scan for the next moof at the real mdat boundary, even
            # when it contains trailing bytes beyond its last indexed sample.
            if src == video:
                extract = ["-map", "0:a", "-f", "s16le", "-"]
                expected = run(*wd, "-i", src, *extract)
                padded = bytearray()
                for typ, data in boxes(wire):
                    payload = data + bytes(11) if typ == b"mdat" else data
                    padded += (len(payload)+8).to_bytes(4,"big") + typ + payload
                output.write_bytes(padded)
                assert run(*wd, "-i", output, *extract) == expected
                assert run(*wd, "-i", "pipe:0", *extract, data=padded) == expected

        # Once the last packet PTS reaches the classic stream duration,
        # MOV stops signaling terminal discard. A smaller positive delay can
        # instead discard more samples. Preserve both source presentations.
        delayed = root / "delayed.mp4"
        master = root / "master.mp4"
        source(wav, 16, 4, 96137, 48000)
        extract = ["-map", "0:a", "-f", "s16le", "-"]
        for codec in ("mp3", "aac", "opus", "vorbis"):
            run(*wd, "-i", wav, "-c:a", codec, "-b:a", "96k", master)
            for author, offset in ((wd, "0.041667"), (wd, "0.125"), (ff, "0.025")):
                run(*author, "-i", video, "-itsoffset", offset, "-i", master,
                    "-map", "0:v", "-map", "1:a", "-c", "copy", delayed)
                expected = run(*wd, "-i", delayed, *extract)
                assert len(expected) == len(run(*ff, "-i", delayed, *extract))
                wire = run(*wd, "-i", delayed, "-map", "0", "-c", "copy",
                           "-movflags", "+empty_moov", "-frag_duration", "100000", "-f", "mp4", "-")
                assert run(*wd, "-i", "pipe:0", *extract, data=wire) == expected, (codec, offset)

            # Omitting movie edits exposes the coded priming. A later track
            # starts at zero and its first packet spans the original delay.
            if codec in ("aac", "mp3"):
                for opts in ([], ["-movflags", "+empty_moov", "-frag_duration", "100000"],
                             ["-frag_duration", "100000"]):
                    receipts = []
                    for tool in (ff, wd):
                        run(*tool, "-i", delayed, "-map", "0", "-c", "copy",
                            "-use_editlist", "0", *opts, output)
                        moov = dict(boxes(output.read_bytes()))[b"moov"]
                        assert all(b"edts" not in dict(boxes(body))
                                   for kind, body in boxes(moov) if kind == b"trak")
                        report = json.loads(run(fp, "-v", "error", "-show_packets",
                                                "-show_data_hash", "sha256", "-of", "json", output))
                        receipts.append(([[p[k] for k in ("stream_index", "pts", "dts", "duration", "data_hash")]
                                          for p in report["packets"]], run(*ff, "-i", output, *extract)))
                    # Physical interleaving can differ between writers.
                    assert sorted(receipts[0][0]) == sorted(receipts[1][0])
                    assert receipts[0][1] == receipts[1][1]
        # A complete delayed index declares its media extent in mdhd.
        # Dropping the last whole moof/mdat must fail even with intact packets.
        last = wire.rindex(b"moof") - 4
        incomplete = subprocess.run([args.wedeo, "inspect", "--verify", "--json", "pipe:0"],
                                    input=wire[:last], capture_output=True, timeout=10)
        assert incomplete.returncode and b"before declared media duration" in incomplete.stderr

        source(wav, 16, 4, 481, 48000)
        # Disabling edits exposes whole coded windows for a fresh encode too.
        for flags, path in (([], master), (["-frag_duration", "100000"], output)):
            run(*wd, "-i", wav, "-c:a", "aac", "-use_editlist", "0", *flags, path)
        untrimmed = run(*ff, "-i", master, *extract)
        assert len(untrimmed) == 2048 * 2 and run(*ff, "-i", output, *extract) == untrimmed

        # Leading and trailing discard overlap in this one-packet presentation.
        run(*wd, "-i", wav, "-c:a", "opus", master)
        run(*wd, "-i", video, "-itsoffset", "0.025", "-i", master,
            "-map", "0:v", "-map", "1:a", "-c", "copy", delayed)
        assert run(*wd, "-i", delayed, *extract) == run(*ff, "-i", delayed, *extract) == b""
        wire = run(*wd, "-i", delayed, "-map", "0", "-c", "copy", "-f", "mp4", "-")
        assert run(*wd, "-i", "pipe:0", *extract, data=wire) == b""

        # Without empty_moov the first actual media samples belong to stbl.
        refs = []
        for tool in (ff, wd):
            wire = run(*tool, "-i", audio, "-c", "copy", "-frag_duration", "100000", "-f", "mp4", "-")
            fields = list(boxes(wire))
            assert [k for k, _ in fields[:4]] == [b"ftyp", b"moov", b"mdat", b"moof"]
            moov = fields[1][1]
            off = moov.index(b"stsz") + 12
            first = int.from_bytes(moov[off:off+4], "big")
            assert first > 0
            refs.append((first, groups(wire)))
        assert refs[0] == refs[1]
        output.write_bytes(wire)
        assert run(*wd, "-i", output, "-f", "s16le", "-") == run(*wd, "-i", audio, "-f", "s16le", "-")
        last = wire.rindex(b"moof") - 4
        incomplete = subprocess.run([args.wedeo, "inspect", "--verify", "--decoded-proof", "--json", "pipe:0"],
                                    input=wire[:last], capture_output=True, timeout=10)
        assert incomplete.returncode and b"fragment sample count" in incomplete.stderr
        for value in ("-1", "2147483648", "invalid"):
            bad = subprocess.run([*wd, "-i", audio, "-c", "copy", "-frag_size", value, "-f", "mp4", "-"],
                                 capture_output=True, timeout=10)
            assert bad.returncode and not bad.stdout, value
    print("MP4 fragment membership, byte and time limits, initialization samples and refusal controls passed.")


if __name__ == "__main__":
    main()
