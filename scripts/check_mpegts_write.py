"""Read Wedeo's actual transport output with an independent FFmpeg/FFprobe."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from check_ac3 import run, sample_array
from check_alac import source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-y"]
    fp = [args.oracle.with_name("ffprobe"), "-v", "error"]
    wd = [args.wedeo, "ffmpeg", "-y"]
    repo = Path(__file__).resolve().parents[1]

    def transport(tool, inputs, *options):
        return run(*tool, *inputs, "-c", "copy", *options, "-metadata", "service_provider=Wedeo",
                   "-f", "mpegts", "pipe:1")

    def decode(tool, path, audio=0):
        return run(*tool, "-i", path, "-map", f"0:a:{audio}", "-f", "s16le", "-")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wav, mono, stereo, native, reference = [root/name for name in
            ("signal.wav", "mono.m4a", "stereo.m4a", "native.ts", "reference.ts")]
        for dest, rate, mask in ((mono, 16000, 4), (stereo, 44100, 3)):
            source(wav, 16, mask, rate + 157, rate)
            run(*ff, "-i", wav, "-c:a", "aac", "-f", "mp4", dest)

        # Whole-file equality checks every PES byte, table CRC, continuity counter and clock.
        for options in ([], ["-mpegts_flags", "latm"], ["-muxdelay", "0"],
                        ["-mpegts_copyts", "1"], ["-mpegts_flags", "initial_discontinuity"]):
            inputs = ["-i", stereo]
            native.write_bytes(transport(wd, inputs, *options))
            reference.write_bytes(transport(ff, inputs, *options))
            assert native.read_bytes() == reference.read_bytes(), options
            audio = decode(ff, native)
            assert any(audio) and audio == decode(ff, reference)
            wire = run(*wd, "-i", "pipe:0", "-c", "copy", *options, "-metadata", "service_provider=Wedeo",
                       "-f", "mpegts", "pipe:1", data=stereo.read_bytes())
            assert wire == native.read_bytes(), options

        asset = repo/"web/samples/h264_aac_320x240.mp4"
        reference.write_bytes(transport(ff, ["-i", asset], "-map", "0"))
        for flags in ([], ["-mpegts_flags", "latm"]):
            native.write_bytes(transport(wd, ["-i", reference], "-map", "0", *flags))
            for media, fmt in (("v", "rawvideo"), ("a", "s16le")):
                def samples(path):
                    return run(*ff, "-threads", "1", "-i", path, "-map", f"0:{media}:0",
                               "-threads", "1", "-f", fmt, "-")
                result = samples(native)
                assert any(result) and result == samples(reference)
            codec = run(*fp, "-select_streams", "a", "-show_entries", "stream=codec_name",
                        "-of", "csv=p=0", native).decode().splitlines()[0].strip(",")
            assert codec == ("aac_latm" if flags else "aac"), codec

        inputs = ["-i", stereo, "-i", mono]
        opts = ["-map", "1:a", "-map", "0:a", "-streamid", "0:500", "-streamid", "1:650",
                "-program", "program_num=42:title=Ice:st=0", "-program", "program_num=73:title=Sea:st=1",
                "-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=fra"]
        native.write_bytes(transport(wd, inputs, *opts))
        reference.write_bytes(transport(ff, inputs, *opts))
        def programs(path):
            data = json.loads(run(*fp, "-show_programs", "-of", "json", path))["programs"]
            return [(p["program_id"], p["pmt_pid"], p["pcr_pid"], p["tags"]["service_name"],
                     [(int(s["id"], 16), int(s["sample_rate"]), s["tags"]["language"])
                      for s in p["streams"]]) for p in data]
        assert programs(native) == programs(reference) == [
            (42, 4096, 500, "Ice", [(500, 16000, "eng")]),
            (73, 4097, 650, "Sea", [(650, 44100, "fra")])]
        for index in range(2):
            assert decode(ff, native, index) == decode(ff, reference, index)

        # Transport exposes every coded MP3 frame, including flush packets
        # which a gapless file discards. Compare explicit PES clocks and
        # drain both decoders at both MPEG granule sizes.
        short = root/"short.wav"
        fields = ["-show_entries", "packet=pts,dts,duration", "-of", "json"]
        for rate in (8000, 22050, 44100):
            frame = 576 if rate < 32000 else 1152
            for n in (1, 47, 48, frame, frame + 1, 8 * frame + 17):
                source(short, 16, 4, n, rate)
                clocks = []
                for tool, out in ((ff, reference), (wd, native)):
                    run(*tool, "-i", short, "-c:a", "libmp3lame", "-muxdelay", "0", out)
                    clocks.append(json.loads(run(*fp, *fields, out))["packets"])
                assert clocks[0] == clocks[1], (rate, n)
                expected = len(clocks[0]) * frame * 2
                assert len(decode(ff, native)) == len(decode(wd, native)) == len(decode(ff, reference)) == expected

        # Reference files group multiple Dolby syncframes in each PES.
        # An input seek starts a fresh decoder at that transport position.
        seek_wav = root / "seek-source.wav"
        source(seek_wav, 16, 4, 2 * 48000 + 93, 48000)
        for codec in ("ac3", "eac3"):
            run(*ff, "-i", seek_wav, "-c:a", codec, "-pes_payload_size", "2930", "-f", "mpegts", reference)
            options = ["-ss", "0.4", "-i", reference, "-t", "0.15", "-map", "0:a"]
            gold = sample_array("h", run(*ff, "-threads", "1", *options, "-f", "s16le", "-"))
            actual = sample_array("h", run(*wd, *options, "-f", "s16le", "-"))
            assert gold and len(actual) == len(gold), codec
            assert max(abs(a-b) for a,b in zip(gold, actual)) <= 1, codec
            fields = ["-show_packets", "-show_entries", "packet=pts,dts,duration,data_hash",
                      "-show_data_hash", "sha256", "-of", "json"]
            results = []
            for tool, file in ((ff, root/"ref-cut.mp4"), (wd, root/"cut.mp4")):
                run(*tool, *options, "-c", "copy", file)
                results.append(json.loads(run(*fp, *fields, file))["packets"])
            assert results[0] and results[0] == results[1], codec
            if codec == "eac3":
                # A forward-only input retains the discovery prefix. Compare
                # the entire packet sequence, with the native writer open.
                wire = reference.read_bytes()
                pipe_opts = ["-ss", "0.4", "-i", "pipe:0", "-t", "0.15", "-c", "copy"]
                ff_cut, wd_cut = root/"ref-pipe.mp4", root/"pipe.mp4"
                run(*ff, *pipe_opts, ff_cut, data=wire)
                proc = subprocess.Popen([*wd, *pipe_opts, wd_cut], stdin=subprocess.PIPE,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                try:
                    proc.stdin.write(wire[:len(wire)//188*3//4*188])
                    proc.stdin.flush()
                    assert proc.wait(timeout=5) == 0, proc.stderr.read()
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                    proc.stdin.close()
                    proc.stderr.close()
                assert json.loads(run(*fp, *fields, wd_cut)) == json.loads(run(*fp, *fields, ff_cut))
                assert decode(ff, wd_cut) == decode(ff, ff_cut)

        # Join two independently timestamped E-AC-3 segments, then cut across the join.
        segments = [
            run(*ff, "-i", reference, "-map", "0:a", "-c", "copy", "-output_ts_offset", offset,
                "-mpegts_copyts", "1", "-mpegts_flags", "initial_discontinuity",
                "-avoid_negative_ts", "disabled", "-f", "mpegts", "-")
            for offset in ("1", "20")
        ]
        joined = root / "joined.ts"
        joined.write_bytes(b"".join(segments))
        for pipe in (False, True):
            cut = ["-i", "pipe:0" if pipe else joined, "-t", "2.6", "-map", "0:a", "-f", "s16le", "-"]
            data = joined.read_bytes() if pipe else None
            counts = []
            for flags in ([], ["-dts_delta_threshold", "30"]):
                gold = sample_array("h", run(*ff, *flags, *cut, data=data))
                actual = sample_array("h", run(*wd, *flags, *cut, data=data))
                assert len(actual) == len(gold) and gold, (pipe, flags)
                assert max(abs(a-b) for a,b in zip(gold, actual)) <= 1, (pipe, flags)
                counts.append(len(gold))
            assert counts[0] > counts[1], (pipe, counts)

        joined.write_bytes(b"".join(reversed(segments)))
        backward = ["-copyts", "-start_at_zero", "-i", joined, "-t", "2.6", "-map", "0:a", "-c", "copy"]
        run(*ff, *backward, ff_cut)
        run(*wd, *backward, wd_cut)
        assert json.loads(run(*fp, *fields, wd_cut)) == json.loads(run(*fp, *fields, ff_cut))
        assert decode(ff, wd_cut) == decode(ff, ff_cut)

        for codec in ("mp2", "mp3", "ac3", "eac3", "dependent"):
            if codec == "dependent":
                raw = repo/"tests/wedeo-oracle/data/eac3_71_tones.eac3"
            else:
                raw = root/("audio." + codec)
                run(*ff, "-i", wav, "-c:a", "libmp3lame" if codec == "mp3" else codec, raw)
            native.write_bytes(transport(wd, ["-i", raw]))
            reference.write_bytes(transport(ff, ["-i", raw]))
            fields = ["-show_packets", "-show_data_hash", "sha256", "-of", "json"]
            packets = json.loads(run(*fp, *fields, native))["packets"]
            assert packets and packets == json.loads(run(*fp, *fields, reference))["packets"], codec
            assert packets == json.loads(run(args.wedeo, "ffprobe", *fields, native))["packets"], codec
            pcm = decode(ff, native)
            assert any(pcm) and pcm == decode(ff, reference), codec
            assert decode(wd, native) == decode(wd, reference), codec

        for options in (["-streamid", "0:17"], ["-streamid", "0:4096"], ["-muxrate", "1000000"]):
            attempt = subprocess.run([*wd, "-i", mono, "-c", "copy", *options, "-f", "mpegts", "-"],
                                     capture_output=True, timeout=10)
            assert attempt.returncode and not attempt.stdout, options
    print("Transport bytes, both AAC framings, picture and sound, programs, MPEG audio, Dolby and refusal controls passed.")


if __name__ == "__main__":
    main()
