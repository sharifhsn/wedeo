"""Verify MPEG-TS AAC audio, packet clocks, PID mapping and the H.264 picture timeline."""
import argparse
import json
from fractions import Fraction
from pathlib import Path
import subprocess
import tempfile

from check_ac3 import run, sample_array
from check_alac import source


def packet_width(wire, size):
    packets = [wire[i:i+188] for i in range(0, len(wire), 188)]
    assert all(len(p) == 188 and p[0] == 0x47 for p in packets)
    prefix = bytes(4) if size == 192 else b""
    suffix = bytes(16) if size == 204 else b""
    return b"".join(prefix+p+suffix for p in packets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    wd = [args.wedeo, "ffmpeg", "-y"]
    ff = [args.oracle, "-v", "error", "-y"]
    fp = [args.oracle.with_name("ffprobe"), "-v", "error"]

    def packets(tool, path, data=None, select=None):
        selector = ["-select_streams", select] if select is not None else []
        return json.loads(run(*tool, *selector, "-show_packets", "-show_data_hash", "sha256",
                              "-of", "json", path, data=data))["packets"]

    def pcm(tool, path, data=None, select="0:a:0"):
        return run(*tool, "-i", path, "-map", select, "-f", "s16le", "-", data=data)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stereo, mono, source_ts, remux, wire_path = [root/n for n in
            ("stereo.wav", "mono.wav", "source.ts", "remux.mp4", "transport.ts")]
        source(stereo, 16, 3, 88237, 44100)
        source(mono, 16, 4, 33137, 16000)
        for latm in (False, True):
            options = ["-mpegts_flags", "latm"] if latm else []
            run(*ff, "-i", stereo, "-c:a", "aac", "-streamid", "0:500", *options, source_ts)
            ref_pcm = pcm(ff, source_ts)
            for width in (188, 192, 204):
                wire = packet_width(source_ts.read_bytes(), width)
                wire_path.write_bytes(wire)
                for pipe in (False, True):
                    path, data = ("pipe:0", wire) if pipe else (wire_path, None)
                    native = pcm(wd, path, data)
                    assert len(native) == len(ref_pcm) and any(native)
                    peak = max(abs(a-b) for a,b in zip(sample_array("h", native), sample_array("h", ref_pcm)))
                    assert peak <= 1, peak
                    assert packets([args.wedeo, "ffprobe"], path, data) == packets(fp, path, data)
                    run(*wd, "-i", path, "-c:a", "copy", remux, data=data)
                    assert pcm(ff, remux) == ref_pcm
        # FFmpeg copies preframed ADTS unchanged even with a LATM PMT tag.
        fixture = Path(__file__).resolve().parents[1]/"tests/wedeo-oracle/data/aac_he_crc.aac"
        run(*ff, "-i", fixture, "-c:a", "copy", "-mpegts_flags", "latm", source_ts)
        fields = ["-show_entries", "stream=codec_name,codec_tag,sample_rate,channels", "-of", "json", source_ts]
        stream = json.loads(run(args.wedeo, "ffprobe", *fields))["streams"]
        assert stream == json.loads(run(*fp, *fields))["streams"]
        assert stream[0]["codec_name"] == "aac" and stream[0]["codec_tag"] == "0x0011"
        run(*wd, "-i", source_ts, "-c:a", "copy", remux)
        assert pcm(ff, remux) == pcm(ff, source_ts)
        # Programs may announce nonsequential audio PIDs, each with its own geometry and language.
        run(*ff, "-i", stereo, "-i", mono, "-map", "0:a", "-map", "1:a", "-c:a", "aac",
            "-streamid", "0:411", "-streamid", "1:707", "-metadata:s:a:0", "language=eng",
            "-metadata:s:a:1", "language=fra", "-program", "program_num=42:st=0",
            "-program", "program_num=73:st=1", source_ts)
        run(*wd, "-i", source_ts, "-map", "0:a:1", "-map", "0:a:0", "-c:a", "copy", remux)
        streams = json.loads(run(*fp, "-show_streams", "-of", "json", remux))["streams"]
        assert [(s["channels"],s["tags"]["language"]) for s in streams] == [(1,"fra"),(2,"eng")]
        for i in range(2):
            assert pcm(ff, remux, select=f"0:a:{i}") == pcm(ff, source_ts, select=f"0:a:{1-i}")
        # Compare all coded payloads and clocks with a separately authored MP4.
        asset = Path(__file__).resolve().parents[1]/"web/samples/h264_aac_320x240.mp4"
        # An explicitly mapped soundtrack can begin after the picture. The
        # enabled PID determines the presentation origin; the seek still
        # selects a transport position using the reference video stream.
        mapped = root / "delayed.ts"
        run(*ff, "-i", asset, "-itsoffset", "0.125", "-i", mono, "-map", "0:v", "-map", "1:a",
            "-c:v", "copy", "-c:a", "aac", mapped)
        for start in ("0", "0.025", "0.4"):
            opts = ["-ss", start, "-i", mapped, "-t", "0.15", "-map", "0:a", "-f", "s16le", "-"]
            gold = sample_array("h", run(*ff, "-threads", "1", *opts))
            actual = sample_array("h", run(*wd, *opts))
            assert gold and len(gold) == len(actual) and max(abs(a-b) for a,b in zip(gold,actual)) <= 1, start
        run(*ff, "-stream_loop", "2", "-i", asset, "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", source_ts)
        reference = root/"reference.mp4"
        run(*ff, "-i", source_ts, "-map", "0", "-c", "copy", reference)
        run(*wd, "-i", source_ts, "-map", "0", "-c", "copy", remux)
        def tracks(path):
            doc = json.loads(run(*fp, "-show_streams", "-show_packets", "-show_data_hash", "sha256", "-of", "json", path))
            return [(Fraction(stream["time_base"]), [packet for packet in doc["packets"]
                     if packet["stream_index"] == stream["index"]]) for stream in doc["streams"]]

        reference_tracks = tracks(reference)
        fragment = root/"fragment.mp4"
        wire = run(*wd, "-i", source_ts, "-map", "0", "-c", "copy", "-f", "mp4", "pipe:1")
        fragment.write_bytes(wire)
        boxes = []
        offset = 0
        while offset < len(wire):
            size = int.from_bytes(wire[offset:offset+4], "big")
            assert 8 <= size <= len(wire)-offset
            boxes.append(wire[offset+4:offset+8])
            offset += size
        assert boxes.count(b"moof") >= 3
        reference_fragment = root/"reference-fragment.mp4"
        reference_fragment.write_bytes(run(*ff, "-i", reference, "-map", "0", "-c", "copy", "-movflags",
                                           "+empty_moov+frag_keyframe+default_base_moof", "-f", "mp4", "-"))
        ref_fragment_tracks = tracks(reference_fragment)
        shift = max(0, -min(tb*packets[0]["dts"] for tb,packets in reference_tracks))
        assert shift > 0
        for output, origin in ((remux, 0), (fragment, shift)):
            native_tracks = tracks(output)
            assert len(native_tracks) == len(reference_tracks) == 2
            for idx, ((tb, expected), (actual_tb, actual)) in enumerate(zip(reference_tracks, native_tracks)):
                assert len(actual) == len(expected)
                # FFprobe reports picture durations in presentation order for
                # classic MOV edits and from trun for fragmented video.
                durations = ref_fragment_tracks[idx][1] if output == fragment and expected[0]["codec_type"] == "video" else expected
                for src, dst, timing in zip(expected, actual, durations):
                    assert src["data_hash"] == dst["data_hash"]
                    assert all(dst[key]*actual_tb == src[key]*tb + origin for key in ("pts", "dts"))
                    assert dst["duration"]*actual_tb == timing["duration"]*tb
        assert pcm(ff, fragment) == pcm(ff, remux) == pcm(ff, source_ts)
        def pictures(path):
            return run(*ff,"-threads","1","-i",path,"-map","0:v:0","-fps_mode","passthrough","-f","rawvideo","-")
        assert pictures(fragment) == pictures(remux) == pictures(reference) == pictures(source_ts)
        # Losing a whole TS packet must not yield a clean native verification receipt.
        wire = source_ts.read_bytes()
        units = [wire[i:i+188] for i in range(0,len(wire),188)]
        audio_pid = int(json.loads(run(*fp,"-select_streams","a:0","-show_entries","stream=id","-of","json",source_ts))["streams"][0]["id"],16)
        k = next(i for i,p in enumerate(units) if i>10 and ((p[1]&31)<<8 | p[2])==audio_pid and not p[1]&64)
        for damaged in (b"".join(units[:k]+units[k+1:]),wire[:-1]):
            result = subprocess.run([args.wedeo,"inspect","--decoded-proof","--json","pipe:0"],
                                    input=damaged,capture_output=True,timeout=15)
            assert result.returncode and not result.stdout
    print("TS file/pipe AAC decode, 188/192/204-byte packet reports, language/PID mapping, AVC/MP4 clocks and integrity controls passed")


if __name__ == "__main__":
    main()
