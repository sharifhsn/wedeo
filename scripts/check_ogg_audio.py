"""Check Ogg audio through encoders, stream-copy pipes and independent full decoders."""
import argparse
import json
import math
import random
import struct
import wave
from pathlib import Path
import subprocess
import tempfile

from check_ac3 import run, sample_array
from check_alac import source
from check_ogg_flac import checksum, page_offsets
from check_aac_encode import snr


def check_opus_transients(wav, ff, wd):
    # Empty short blocks in coupled CELT bands consume the same PRNG across speakers.
    samples = 24097
    for channels in (2, 6):
        rng = random.Random(48)
        data = bytearray()
        for i in range(samples):
            for ch in range(channels):
                tone = 7200 * math.sin(i * (0.05 + 0.017 * ch))
                burst = rng.randrange(-15500, 15500) if i % 1411 < 100 else 0
                data.extend(struct.pack("<h", int(tone + burst)))
        with wave.open(str(wav), "wb") as output:
            output.setparams((channels, 2, 48000, 0, "NONE", ""))
            output.writeframes(data)
        for application, cutoff, bitrate in (("lowdelay", 20000, 48000), ("voip", 4000, 12000), ("voip", 20000, 26000)):
            wire = run(*ff, "-i", wav, "-c:a", "libopus", "-application", application,
                       "-cutoff", str(cutoff), "-frame_duration", "20", "-b:a", str(bitrate * channels),
                       "-f", "ogg", "pipe:1")
            opts = ["-i", "pipe:0", "-f", "s16le", "pipe:1"]
            expected = sample_array("h", run(*ff, *opts, data=wire))
            actual = sample_array("h", run(*wd, *opts, data=wire))
            assert len(actual) == len(expected) == samples * channels
            peak = max(abs(a - b) for a, b in zip(actual, expected))
            assert peak <= 1, (channels, application, cutoff, peak)
            if application == "lowdelay":
                disabled = ["-apply_phase_inv:a:0", "off", *opts]
                gold = sample_array("h", run(*ff, *disabled, data=wire))
                native = sample_array("h", run(*wd, *disabled, data=wire))
                assert gold != expected and len(gold) == len(native) == len(expected)
                assert max(abs(a - b) for a,b in zip(gold,native)) <= 1
                if channels == 2:
                    # File groups have independent decoder settings even when the
                    # streams are mapped in reverse order.
                    other = wav.with_suffix(".opus")
                    other.write_bytes(wire)
                    dest = wav.with_suffix(".mkv")
                    run(*wd, "-apply_phase_inv", "0", "-i", "pipe:0", "-i", other,
                        "-map", "1:a", "-map", "0:a", "-c:a", "pcm_s16le", dest, data=wire)
                    for ordinal, reference in enumerate((expected, gold)):
                        got = sample_array("h", run(*ff, "-i", dest, "-map", f"0:a:{ordinal}", "-f", "s16le", "-"))
                        assert len(got) == len(reference) and max(abs(a-b) for a,b in zip(got,reference)) <= 1
                    # An encoder-private option must select its output stream.
                    # Compare payloads to two standalone encodes of the same PCM.
                    probe = ff[0].with_name("ffprobe")
                    def payloads(i):
                        data = run(probe, "-v", "error", "-select_streams", f"a:{i}", "-show_entries",
                                   "packet=data_hash", "-show_data_hash", "sha256", "-of", "json", dest)
                        return [packet["data_hash"] for packet in json.loads(data)["packets"]]
                    settings = ["-c:a", "libopus", "-b:a", "40000", "-application", "lowdelay"]
                    for key, values in (("apply_phase_inv", ("0","1")), ("frame_duration", ("5","20"))):
                        single = []
                        for val in values:
                            run(*wd, "-i", wav, *settings, "-" + key, val, dest)
                            single.append(payloads(0))
                        run(*wd, "-i", wav, "-map", "0:a", "-map", "0:a", *settings,
                            "-" + key, values[1], "-" + key + ":a:0", values[0], dest)
                        assert single[0] != single[1] and [payloads(0),payloads(1)] == single, key
                    for tool in (ff,wd):
                        bad = subprocess.run([*tool, "-i", wav, *settings, "-sample_fmt", "fltp", dest],
                                             capture_output=True, timeout=20)
                        assert bad.returncode == 234, bad.stderr
                    bad = subprocess.run([*wd, "-apply_phase_inv:7", "0", *opts], input=wire,
                                         capture_output=True, timeout=20)
                    assert bad.returncode == 234 and not bad.stdout
            if channels == 2 and cutoff == 4000:
                # The input seek resets FFmpeg's only audio page on this short pipe.
                seek = ["-ss", "0.025", "-i", "pipe:0", "-t", "0.145", "-f", "s16le", "pipe:1"]
                assert run(*ff, *seek, data=wire) == run(*wd, *seek, data=wire) == b""
                # One complete audio packet, followed by a separate delayed frame.
                # Use page framing so encoder thread count cannot change the fixture.
                pages = run(*ff, "-i", wav, "-c:a", "libopus", "-application", "voip",
                            "-cutoff", "4000", "-b:a", "24000", "-page_duration", "20000",
                            "-f", "ogg", "pipe:1")
                start, body, end = list(page_offsets(pages))[2]
                single = bytearray(pages[:end])
                assert sum(lace < 255 for lace in single[start+27:body]) == 1
                single[start+5] |= 4
                # This final granule makes the end padding exceed the first
                # decoder output. Pre-skip and the delayed flush still apply.
                assert single[start+5] & 4
                struct.pack_into("<q", single, start+6, 1)
                single[start+22:start+26] = bytes(4)
                struct.pack_into("<I", single, start+22, checksum(single[start:end]))
                ref = sample_array("h", run(*ff, *opts, data=single))
                got = sample_array("h", run(*wd, *opts, data=single))
                assert len(ref) == len(got) == 624 * channels, (len(ref), len(got))
                assert max(abs(a-b) for a,b in zip(ref,got)) <= 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff = [args.oracle, "-v", "error", "-xerror", "-y"]
    wd = [args.wedeo, "ffmpeg", "-y"]

    def pcm(path, index=0):
        return run(*ff, "-i", path, "-map", f"0:a:{index}", "-f", "f32le", "-")

    def packets(path, index=0):
        report = run(args.oracle.with_name("ffprobe"), "-v", "error", "-select_streams",
                     f"a:{index}", "-show_entries", "packet=pts,duration,data_hash",
                     "-show_data_hash", "sha256", "-of", "json", path)
        return json.loads(report)["packets"]

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        wav, out, ref, read = (root / name for name in ("in.wav", "out", "ref", "read.wav"))
        check_opus_transients(wav, ff, wd)
        # The first and last audio packets can share an EOS page on a short
        # frame-limited export. Splitting that page changes the decoder discard.
        source(wav, 16, 4, 24097, 48000)
        for offset in ("0", "0.2"):
            opts = ["-itsoffset", offset, "-i", wav, "-c:a", "libvorbis", "-frames:a", "1", "-f", "ogg"]
            run(*ff, *opts, ref)
            out.write_bytes(run(*wd, *opts, "pipe:1"))
            assert len(pcm(out)) == len(pcm(ref)) > 0
            fields = ["-v", "error", "-show_entries", "stream=start_pts,duration_ts", "-of", "json"]
            probe = args.oracle.with_name("ffprobe")
            assert json.loads(run(probe, *fields, out)) == json.loads(run(probe, *fields, ref)), offset
        for codec, fmt, rate, mask, frames, options in [
            ("opus", "ogg", 8000, 4, 2703, []),
            ("opus", "mp4", 8000, 4, 2703, []),
            ("opus", "ogg", 48000, 3, 299, ["-frame_duration", "5", "-application", "lowdelay"]),
            ("opus", "matroska", 48000, 3, 7331, ["-mapping_family", "255"]),
            ("opus", "matroska", 48000, 0x3f, 24097, ["-mapping_family", "1"]),
            ("vorbis", "ogg", 16000, 4, 8001, ["-q:a", "3"]),
            ("vorbis", "ogg", 48000, 3, 24097, ["-b:a", "96000"]),
            ("vorbis", "matroska", 48000, 0x63f, 24097, []),
        ]:
            source(wav, 16, mask, frames, rate)
            encode = ["-c:a", "lib" + codec, *options, "-f", fmt]
            if fmt == "ogg":
                out.write_bytes(run(*wd, "-i", "pipe:0", *encode, "pipe:1", data=wav.read_bytes()))
            else:
                run(*wd, "-i", wav, *encode, out)
            expected = sample_array("f", pcm(out))
            run(*wd, "-i", out, "-c:a", "pcm_f32le", read)
            actual = sample_array("f", pcm(read))
            channels = mask.bit_count()
            output_rate = 48000 if codec == "opus" else rate
            assert len(expected) == len(actual) == frames * output_rate // rate * channels, (codec, fmt)
            # Check each speaker independently so a silent or swapped channel is visible.
            for ch in range(channels):
                x, y = expected[ch::channels], actual[ch::channels]
                assert any(x) and snr(x, y) > 60, (codec, ch)
            if codec == "opus" and not (fmt == "mp4" and rate < 48000):
                run(*ff, "-i", wav, *encode, ref)
                clocks = lambda path: [(p["pts"], p["duration"]) for p in packets(path)]
                assert clocks(out) == clocks(ref), (codec, fmt, options)
        # Independent source, two tracks with different lengths and languages.
        second, container, copied = root / "second.wav", root / "source.mka", root / "copy.mka"
        source(wav, 16, 3, 18037, 48000)
        source(second, 16, 4, 64831, 48000)
        run(*ff, "-i", wav, "-i", second, "-map", "0:a", "-map", "1:a", "-c:a:0", "libopus",
            "-c:a:1", "libvorbis", "-metadata:s:a:0", "language=eng",
            "-metadata:s:a:1", "language=fra", "-f", "matroska", container)
        run(*wd, "-i", container, "-c", "copy", "-f", "ogg", out)
        run(*wd, "-i", "pipe:0", "-c", "copy", copied, data=out.read_bytes())
        proof = json.loads(run(args.wedeo, "inspect", "--verify", "--json", out))
        assert proof["health"]["is_clean"]
        assert [(t["codec"], t["language"]) for t in proof["tracks"]] == [("opus", "eng"), ("vorbis", "fra")]
        for index in (0, 1):
            hashes = lambda path: [p["data_hash"] for p in packets(path, index)]
            assert hashes(container) == hashes(out) == hashes(copied)
            assert pcm(container, index) == pcm(out, index) == pcm(copied, index)
        # Even a sub-second Vorbis source with only one EOS audio page must
        # retain its original presented samples on an Ogg-to-Ogg stream copy.
        run(*ff, "-i", wav, "-c:a", "libvorbis", "-f", "ogg", ref)
        run(*wd, "-i", ref, "-c", "copy", "-f", "ogg", out)
        assert pcm(out) == pcm(ref) and packets(out) == packets(ref)
        # Object type 0xDD uses the mp4a entry and Vorbis headers. Exercise
        # both external readback and our own decoder, including a short EOS.
        for mask, rate, n in [(4, 48000, 37), (4, 16000, 16037), (3, 44100, 44137), (0x3f, 48000, 48037), (3, 96000, 96037)]:
            source(wav, 16, mask, n, rate)
            run(*wd, "-i", wav, "-c:a", "libvorbis", "-f", "mp4", out)
            probe_args = ["-show_packets", "-show_data_hash", "sha256", "-show_entries",
                          "stream=codec_name,sample_rate,channels,time_base,duration_ts", "-of", "json"]
            independent = json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", *probe_args, out))
            assert independent["streams"][0]["codec_name"] == "vorbis"
            assert independent == json.loads(run(args.wedeo, "ffprobe", *probe_args, out))
            expected = run(*ff, "-i", out, "-f", "s16le", "-")
            got = run(*wd, "-i", "pipe:0", "-f", "s16le", "pipe:1", data=out.read_bytes())
            assert len(got) == len(expected) == n * mask.bit_count() * 2
            assert max(abs(a-b) for a,b in zip(sample_array("h", got),sample_array("h", expected))) <= 1
            for fmt in ("ogg", "matroska", "mp4"):
                run(*wd, "-i", wav, "-c:a", "libvorbis", "-f", fmt, ref)
                file_packets = ["-show_packets", "-show_data_hash", "sha256", "-of", "json", ref]
                assert json.loads(run(args.wedeo, "ffprobe", *file_packets)) == json.loads(
                    run(args.oracle.with_name("ffprobe"), "-v", "error", *file_packets)), (fmt, rate, n)
                run(*wd, "-i", ref, "-c:a", "copy", "-f", "mp4", copied)
                assert [p["data_hash"] for p in packets(ref)] == [p["data_hash"] for p in packets(copied)]
                assert pcm(ref) == pcm(copied), (fmt, rate, mask, n)
        # Input-side copy starts from a physical Ogg page. Compare the
        # complete packet sequence and decoded sound, including its preroll.
        for encoder, rate, frames, options, start, output_seek in [
            ("libopus", 48000, 288137, ["-page_duration", "200000"], "0.4", []),
            ("libvorbis", 48000, 288137, [], "5.65", []),
            ("flac", 48000, 288137, [], "1.041", []),
            # End trim with variable Opus and Vorbis packet sizes.
            ("libopus", 48000, 819360, ["-frame_duration", "5"], "17.023", []),
            ("libvorbis", 44100, 708687, [], "16.023", []),
            ("libopus", 48000, 321600, ["-frame_duration", "60", "-page_duration", "2500000"],
             "6.653", []),
            # A delayed single FLAC packet exposes the high-rate MP4 entry
            # used by the reference demuxer to compute sample discard.
            ("flac", 96000, 288137, [], "0.990", ["-ss", "0.05"]),
        ]:
            source(wav, 16, 4, frames, rate)
            run(*ff, "-i", wav, "-c:a", encoder, *options, "-f", "ogg", ref)
            cut = ["-ss", start, "-i", ref, *output_seek, "-t", "0.15", "-map", "0:a",
                   "-c", "copy", "-f", "mp4"]
            run(*ff, *cut, out)
            run(*wd, *cut, copied)
            expected = packets(out)
            sound = pcm(out)
            assert expected and any(sound)
            assert packets(copied) == expected and pcm(copied) == sound, (encoder, start)
            if encoder == "libopus" and start == "0.4":
                wire = ref.read_bytes()
                pipe_reference, pipe_copy = root / "reference-pipe.mp4", root / "copied-pipe.mp4"
                for tool, movie in ((ff, pipe_reference), (wd, pipe_copy)):
                    run(*tool, "-ss", start, "-i", "pipe:0", *cut[4:], movie, data=wire)
                assert packets(pipe_copy) == packets(pipe_reference) and pcm(pipe_copy) == pcm(pipe_reference)
                # A copied Opus tail can have a different presentation length from its TOC.
                mkv_cut = ["-ss", "0.025", "-i", "pipe:0", "-c:a", "copy", "-f", "matroska"]
                for tool, movie in ((ff, pipe_reference), (wd, pipe_copy)):
                    run(*tool, *mkv_cut, movie.with_suffix(".mkv"), data=wire)
                assert packets(pipe_copy.with_suffix(".mkv")) == packets(pipe_reference.with_suffix(".mkv"))
                # A one-sample change at the second page can admit one more
                # encoder frame at the output deadline. Check every sample.
                for pos in (9288, 9289):
                    seek = ["-ss", f"{pos / rate:.9f}", "-i"]
                    output = ["-t", "0.1", "-f", "s16le", "-"]
                    for path in (ref, "pipe:0"):
                        feed = wire if path == "pipe:0" else None
                        gold = sample_array("h", run(*ff, *seek, path, *output, data=feed))
                        got = sample_array("h", run(*wd, *seek, path, *output, data=feed))
                        assert gold and len(got) == len(gold), pos
                        assert max(abs(a-b) for a,b in zip(got, gold)) <= 1, pos
                # Both consumers must flush their selected output while the
                # producer is still open. Keep the final half of the link back.
                live = root / "live.mp4"
                cmd = [*wd, "-ss", start, "-i", "pipe:0", "-t", "0.15", "-map", "0:a",
                       "-map", "0:a", "-c:a:0", "copy", "-c:a:1", "flac", live]
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.PIPE)
                try:
                    proc.stdin.write(wire[:len(wire)//2])
                    proc.stdin.flush()
                    assert proc.wait(timeout=5) == 0, proc.stderr.read()
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                    proc.stdin.close()
                    proc.stderr.close()
                assert packets(live, 0) == packets(pipe_reference)
                decoded = sample_array("h", run(*ff, "-i", live, "-map", "0:a:1", "-f", "s16le", "-"))
                reference = sample_array("h", run(*ff, "-ss", start, "-i", "pipe:0", "-t", "0.15", "-f", "s16le", "-", data=wire))
                assert len(decoded) == len(reference) and max(abs(a-b) for a,b in zip(decoded, reference)) <= 1
            # Frame-threaded FFmpeg can distribute leading FLAC skips across
            # workers. Compare each actual decoded sample to one reference decoder.
            decode = ["-i", copied, "-f", "s16le", "-"]
            native = sample_array("h", run(*wd, *decode))
            oracle = sample_array("h", run(*ff, "-threads", "1", *decode))
            assert native and len(native) == len(oracle), (encoder, rate, start)
            tolerance = 0 if encoder == "flac" else 1
            assert max(abs(a - b) for a, b in zip(native, oracle)) <= tolerance, (encoder, start)
        # Generate a stock reference file as an independent input to Wedeo.
        source(wav, 16, 4, 16037, 16000)
        run(*ff, "-i", wav, "-c:a", "libvorbis", "-f", "mp4", ref)
        run(*wd, "-i", ref, "-c:a", "copy", "-f", "mp4", copied)
        assert packets(ref) == packets(copied) and pcm(ref) == pcm(copied)
        bad = subprocess.run([*wd, "-i", wav, "-c:a", "opus", "-frame_duration", "13",
                              "-f", "ogg", out], capture_output=True)
        assert bad.returncode and b"frame_duration" in bad.stderr

    print("Opus and Vorbis encode, EOS, per-speaker decode, packet clocks, two-track remux and pipes passed.")


if __name__ == "__main__":
    main()
