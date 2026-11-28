"""Check exact edited AAC PCM, packet payloads and clock origins on real MP4 file and pipe outputs."""
import argparse
from fractions import Fraction
import json
import subprocess
from pathlib import Path
import tempfile

from check_ac3 import run
from check_alac import source


def top_level(data):
    types = []
    i = 0
    while i < len(data):
        size = int.from_bytes(data[i:i + 4], "big")
        types.append(data[i + 4:i + 8])
        if size == 1:
            size = int.from_bytes(data[i + 8:i + 16], "big")
        assert 8 <= size <= len(data) - i
        i += size
    return types


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]
    fp = [args.oracle.with_name("ffprobe"), "-v", "error"]

    def pcm(tool, path, data=None, track=0):
        return run(*tool, "-i", path, "-map", f"0:a:{track}", "-f", "s16le", "-", data=data)

    def probe(tool, path):
        return json.loads(run(*tool, "-show_streams", "-show_format", "-show_packets",
                              "-show_data_hash", "sha256", "-of", "json", path))

    def compare_clocks(original, copied, shift):
        assert len(original["streams"]) == len(copied["streams"])
        for src, dst in zip(original["streams"], copied["streams"]):
            a = [p for p in original["packets"] if p["stream_index"] == src["index"]]
            b = [p for p in copied["packets"] if p["stream_index"] == dst["index"]]
            assert [p["data_hash"] for p in a] == [p["data_hash"] for p in b]
            source_tb, output_tb = Fraction(src["time_base"]), Fraction(dst["time_base"])
            for x, y in zip(a, b):
                for clock in ("pts", "dts"):
                    error = y[clock]*output_tb - x[clock]*source_tb - shift
                    assert abs(error) <= output_tb, (clock, error, output_tb)

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        wav, src, frag, copy = (root/name for name in ("voice.wav", "source.mp4", "frag.mp4", "copy.mp4"))
        # An explicitly empty initialization segment cannot describe a future
        # encoder trim. Compare the wire clocks and independently decoded length.
        source(wav, 16, 4, 16393, 48000)
        for layout in ("+empty_moov", "+delay_moov"):
            for avoid in ("auto", "make_zero"):
                opts = ["-itsoffset", "0.125", "-i", wav, "-ar", "32000", "-frames:a", "1",
                        "-c:a", "aac", "-movflags", layout, "-frag_duration", "40000",
                        "-avoid_negative_ts", avoid, "-f", "mp4", "pipe:1"]
                reports = []
                for tool in (ff, wd):
                    wire = run(*tool, *opts)
                    frag.write_bytes(wire)
                    info = probe(fp, frag)
                    reports.append(([(p["pts"], p["dts"], p["duration"]) for p in info["packets"]],
                                    info["streams"][0]["duration_ts"], len(pcm(ff, frag))))
                assert reports[0] == reports[1] and reports[0][0], (layout, avoid)
        for rate, mask, count in ((8000, 4, 1), (48000, 4, 1023), (48000, 4, 1024),
                                  (44100, 0x3f, 31093), (44100, 3, 88237)):
            source(wav, 16, mask, count, rate)
            run(*ff, "-i", wav, "-c:a", "aac", "-movflags", "+faststart", src)
            decoded = pcm(ff, src)
            native = pcm(wd, src)
            original = probe(fp, src)
            assert len(decoded) == len(native) == count * mask.bit_count() * 2
            # A forward-only source and sink; the existing index precedes the media.
            data = run(*wd, "-i", "pipe:0", "-c:a", "copy", "-f", "mp4", "pipe:1", data=src.read_bytes())
            assert b"moof" in top_level(data)
            frag.write_bytes(data)
            assert pcm(ff, "pipe:0", data) == decoded
            assert pcm(wd, "pipe:0", data) == native
            receipt = probe(fp, frag)
            smpb = receipt["format"].get("tags", {}).get("iTunSMPB")
            shift = Fraction(0)
            if count % 1024:
                priming, padding, samples = (int(v, 16) for v in smpb.split()[1:4])
                assert samples == count and 0 < padding < 1024
                shift = Fraction(priming, rate)
                assert receipt["packets"][-1]["side_data_list"][-1]["discard_padding"] == padding
                ours = probe([args.wedeo, "ffprobe"], frag)
                assert ours["packets"] == receipt["packets"], (rate, count, next(((x,y) for x,y in zip(ours["packets"],receipt["packets"]) if x!=y), None))
            else:
                assert smpb is None
            compare_clocks(original, receipt, shift)
            run(*wd, "-i", frag, "-c:a", "copy", "-movflags", "+empty_moov+frag_keyframe", copy)
            assert b"moof" in top_level(copy.read_bytes()) and pcm(ff, copy) == decoded
        # Explicit absolute timestamps retain the original timeline; choose a
        # front-loaded sample index to carry both exact timestamps and tail trim.
        data = run(*wd, "-copyts", "-i", src, "-c:a", "copy", "-movflags", "+faststart",
                   "-f", "mp4", "pipe:1")
        boxes = top_level(data)
        assert b"moof" not in boxes and boxes.index(b"moov") < boxes.index(b"mdat")
        copy.write_bytes(data)
        compare_clocks(probe(fp, src), probe(fp, copy), Fraction(0))
        assert pcm(ff, copy) == decoded

        # A full earlier fragment is independently decodable. It must still
        # fail drain verification if the declared tail fragment never arrived.
        long_source = root/"long.mp4"
        run(*ff, "-stream_loop", "25", "-i", wav, "-c:a", "aac", "-b:a", "320000",
            "-movflags", "+faststart", long_source)
        wire = run(*wd, "-i", long_source, "-c:a", "copy", "-f", "mp4", "-")
        kinds = top_level(wire)
        assert kinds.count(b"moof") >= 2
        assert pcm(ff, "pipe:0", wire) == pcm(ff, long_source)
        offset = 0
        for kind in kinds:
            if kind == b"moof":
                last_fragment = offset
            offset += int.from_bytes(wire[offset:offset+4], "big")
        truncated = subprocess.run([args.wedeo, "inspect", "--decoded-proof", "--json", "pipe:0"],
                                   input=wire[:last_fragment], capture_output=True, timeout=20)
        assert truncated.returncode and not truncated.stdout and b"sample count" in truncated.stderr
        # Test both possible track orders. The freeform gapless tag must be
        # associated with the soundtrack and must not shift A/V sync on recopy.
        video = Path(__file__).resolve().parents[1]/"web/samples/h264_aac_320x240.mp4"
        master = root/"movie.mp4"
        # Ten milliseconds consumes part of AAC priming. FFmpeg needs both
        # the real tail discard and a matching media origin in an empty moov.
        run(*wd, "-i", video, "-itsoffset", "0.010", "-i", src,
            "-map", "0:v", "-map", "1:a", "-c", "copy", master)
        original = probe(fp, master)
        data = run(*wd, "-i", master, "-map", "0", "-c", "copy",
                   "-movflags", "+empty_moov", "-f", "mp4", "-")
        assert pcm(ff, "pipe:0", data) == pcm(ff, master)
        assert pcm(wd, "pipe:0", data) == pcm(wd, master)
        frag.write_bytes(data)
        copied = probe(fp, frag)
        first_audio = next(p for p in original["packets"] if p["stream_index"] == 1)
        shift = -first_audio["dts"] * Fraction(original["streams"][1]["time_base"])
        assert shift > 0
        compare_clocks(original, copied, shift)
        for order in (("0:v", "1:a"), ("1:a", "0:v")):
            run(*ff, "-i", video, "-i", src, "-map", order[0], "-map", order[1], "-c", "copy", master)
            original = probe(fp, master)
            expected = pcm(ff, master)
            pictures = ["-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
            pixels = run(*ff, "-threads", "1", "-i", master, *pictures)
            previous = master
            for dest in (frag, copy):
                data = run(*wd, "-i", previous, "-map", "0", "-c", "copy", "-f", "mp4", "-")
                dest.write_bytes(data)
                receipt = probe(fp, dest)
                g = receipt["format"]["tags"]["iTunSMPB"].split()
                compare_clocks(original, receipt, Fraction(int(g[1], 16), 44100))
                assert pcm(ff, dest) == expected
                assert run(*ff, "-threads", "1", "-i", dest, *pictures) == pixels
                previous = dest
        for name in ("aac_he.m4a", "aac_hev2.m4a", "aac_ld.m4a", "aac_eld.m4a"):
            path = Path(__file__).resolve().parents[1]/"tests/wedeo-oracle/data"/name
            data = run(*wd, "-i", path, "-c:a", "copy", "-f", "mp4", "-")
            assert b"moof" in top_level(data)
            assert pcm(ff, "pipe:0", data) == pcm(ff, path), name
            assert pcm(wd, "pipe:0", data) == pcm(wd, path), name

        # A millisecond movie clock may round the edit to zero or stop just
        # before a whole trailing AU. Match the source presentation in both cases.
        for count in (1, 1025):
            source(wav, 16, 4, count, 48000)
            run(*ff, "-i", wav, "-c:a", "aac", "-movie_timescale", "1000", master)
            data = run(*wd, "-i", master, "-c:a", "copy", "-f", "mp4", "-")
            assert pcm(ff, "pipe:0", data) == pcm(ff, master)
            assert len(pcm(wd, master)) == len(pcm(ff, master))
            assert pcm(wd, "pipe:0", data) == pcm(wd, master)
        # Separate input files undergo stored-edit negotiation before writing
        # a common faststart index to stdout.
        second = Path(__file__).resolve().parents[1]/"tests/wedeo-oracle/data/aac_he.m4a"
        data = run(*wd, "-i", src, "-i", second, "-map", "1:a:0", "-map", "0:a:0",
                   "-c:a", "copy", "-movflags", "+faststart", "-f", "mp4", "-")
        assert b"moof" not in top_level(data)
        copy.write_bytes(data)
        assert pcm(ff, copy, track=0) == pcm(ff, second)
        assert pcm(ff, copy, track=1) == pcm(ff, src)
        # A partial stream copy must never inherit gapless counts from the full index.
        data = run(*wd, "-i", src, "-t", "0.25", "-c:a", "copy", "-f", "mp4", "-")
        frag.write_bytes(data)
        assert "iTunSMPB" not in probe(fp, frag)["format"].get("tags", {})
    print("Edited AAC file/pipe PCM, timestamps, packet hashes, true fragments, faststart and A/V recopy passed")


if __name__ == "__main__":
    main()
