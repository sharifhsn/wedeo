"""Check physical MPEG audio packets and exact decoded presentation on streamed MP4."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from check_ac3 import run, sample_array
from check_alac import source
from check_fragmented_aac import top_level


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    wd = [args.wedeo, "ffmpeg", "-y"]
    ff = [args.oracle, "-v", "error", "-y"]

    def pcm(tool, path, *opts):
        return run(*tool, *opts, "-i", path, "-f", "s16le", "-")

    def hashes(path):
        doc = json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", "-ignore_editlist", "1",
                             "-show_packets", "-show_data_hash", "sha256", "-of", "json", path))
        return [p["data_hash"] for p in doc["packets"]]

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        wav, classic, frag = [folder/name for name in ("input.wav", "source.mp4", "fragment.mp4")]
        # A delayed moov with just an open media edit shifts the packet clock.
        # There is no classic sample index from which to derive a leading skip.
        source(wav, 16, 4, 24253, 48000)
        for codec in ("mp2", "libmp3lame", "ac3", "eac3"):
            run(*ff, "-i", wav, "-c:a", codec, "-frag_duration", "180000",
                "-movflags", "delay_moov+default_base_moof", frag)
            for options in ([], ["-itsoffset", "-0.217"], ["-ss", "0"]):
                opts = [*options, "-i", "pipe:0", "-f", "s16le", "-"]
                x, y = (sample_array("h", run(*tool, *opts, data=frag.read_bytes())) for tool in (ff, wd))
                assert len(x) == len(y) and x and max(abs(a-b) for a,b in zip(x,y)) <= 1, (codec, options)
            remuxed = []
            for tool, name in ((ff, "ref"), (wd, "native")):
                dest = folder / (name + ".mkv")
                run(*tool, "-itsoffset", "-0.217", "-i", frag, "-c", "copy", dest)
                packets = run(args.oracle.with_name("ffprobe"), "-v", "error", "-show_entries",
                              "packet=pts,dts,duration,data_hash:packet_side_data", "-show_data_hash",
                              "sha256", "-of", "json", dest)
                remuxed.append((json.loads(packets)["packets"], pcm(ff, dest)))
            assert remuxed[0] == remuxed[1], codec
        for codec, rate, count in (("aac", 44100, 44137), ("mp3", 8000, 1), ("mp3", 16000, 577), ("mp3", 44100, 44137),
                                   ("mp2", 48000, 96037)):
            source(wav, 16, 4, count, rate)
            run(*wd, "-i", wav, "-c:a", codec, "-strict", "-1", classic)
            packets, native, reference = hashes(classic), pcm(wd, classic), pcm(ff, classic)
            assert len(native) == len(reference) == count * 2
            raw = pcm(ff, wav)
            for inputs, data in ((["-i", wav], None),
                                 (["-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0"], raw)):
                fresh = run(*wd, *inputs, "-c:a", codec, "-strict", "-1", "-f", "mp4", "pipe:1", data=data)
                frag.write_bytes(fresh)
                assert b"moof" in top_level(fresh) and hashes(frag) == packets
                assert pcm(wd, frag) == native
                assert pcm(ff, frag, *([] if codec == "aac" else ["-ss", "0"])) == reference
            wire = classic.read_bytes()
            for _ in range(2):
                wire = run(*wd, "-i", "pipe:0", "-c", "copy", "-movflags", "+empty_moov+frag_keyframe",
                           "-f", "mp4", "pipe:1", data=wire)
                frag.write_bytes(wire)
                assert b"moof" in top_level(wire) and b"iTunSMPB" in wire
                assert hashes(frag) == packets and pcm(wd, frag) == native
                assert run(*wd, "-i", "pipe:0", "-f", "s16le", "-", data=wire) == native
                # FFmpeg 9.1 applies MPEG audio's initial skip in mov_read_seek.
                assert pcm(ff, frag, "-ss", "0") == reference
                fields = ["-show_packets", "-show_data_hash", "sha256", "-of", "json", frag]
                native_packets = json.loads(run(args.wedeo, "ffprobe", *fields))["packets"]
                reference_packets = json.loads(run(args.oracle.with_name("ffprobe"), "-v", "error", *fields))["packets"]
                assert native_packets == reference_packets
                proof = json.loads(run(args.wedeo, "inspect", "--verify", "--decoded-proof", "--json", frag))
                assert proof["verified"] and proof["decoded_tracks"][0]["audio_sample_frames"] == count

        # A complete moof+mdat can be missing without leaving a partial box.
        # Strict verification must drain the entire declared sample index.
        run(*ff, "-stream_loop", "23", "-i", wav, "-c:a", "mp2", "-b:a", "320k", classic)
        wire = run(*wd, "-i", classic, "-c", "copy", "-f", "mp4", "-")
        types = top_level(wire)
        assert types.count(b"moof") >= 2 and b"iTunSMPB" in wire
        offset = 0
        for kind in types:
            if kind == b"moof":
                last_fragment = offset
            offset += int.from_bytes(wire[offset:offset+4], "big")
        failed = subprocess.run([args.wedeo, "inspect", "--verify", "--decoded-proof", "--json", "pipe:0"],
                                input=wire[:last_fragment], capture_output=True, timeout=30)
        assert failed.returncode and b"fragment sample count" in failed.stderr
        # EOS for a long source arrives after the first fragment was emitted.
        # WAV has an exact PCM extent; a raw pipe only reveals its tail at EOS.
        long_wav = folder/"long.wav"
        run(*ff, "-stream_loop", "23", "-i", wav, "-c:a", "pcm_s16le", long_wav)
        opts = ["-c:a", "mp2", "-b:a", "320k", "-f", "mp4"]
        run(*wd, "-i", long_wav, *opts, classic)
        reference = pcm(wd, classic)
        for known in (True, False):
            inputs, data = (["-i", long_wav], None) if known else (
                ["-f", "s16le", "-ar", "48000", "-ac", "1", "-i", "pipe:0"], pcm(ff, long_wav))
            wire = run(*wd, *inputs, *opts, "pipe:1", data=data)
            frag.write_bytes(wire)
            assert top_level(wire).count(b"moof") >= 2 and (b"iTunSMPB" in wire) == known
            assert pcm(wd, frag) == reference and hashes(frag) == hashes(classic)
            delivery = folder/"delivery.mp4"
            delivery.write_bytes(run(*wd, "-i", frag, "-c", "copy", "-movflags", "+faststart", "-f", "mp4", "-"))
            assert b"moof" not in top_level(delivery.read_bytes()) and hashes(delivery) == hashes(classic)
            assert pcm(wd, delivery) == reference and pcm(ff, delivery) == pcm(ff, classic)
        for codec, rate, count, options in (
            ("ac3", 48000, 96037, []),
            ("eac3", 48000, 48133, ["-b:a", "2400k"]),
            ("opus", 16000, 16137, ["-frame_duration", "5"]),
            ("vorbis", 44100, 44137, []),
        ):
            source(wav, 16, 3, count, rate)
            enc = ["-c:a", codec, *options, "-strict", "-1", "-f", "mp4"]
            run(*wd, "-i", wav, *enc, classic)
            masters = [pcm(tool, classic) for tool in (wd, ff)]
            packets = hashes(classic)
            for inputs, data in ((["-i", wav], None),
                                 (["-f", "s16le", "-ar", str(rate), "-ac", "2", "-i", "pipe:0"], pcm(ff, wav))):
                wire = run(*wd, *inputs, *enc, "pipe:1", data=data)
                frag.write_bytes(wire)
                assert b"moof" in top_level(wire) and b"iTunSMPB" in wire
                assert hashes(frag) == packets and pcm(wd, frag) == masters[0]
                if codec in ("opus", "vorbis"):
                    assert pcm(ff, frag) == masters[1]
                proof = json.loads(run(args.wedeo, "inspect", "--verify", "--decoded-proof", "--json", frag))
                assert proof["decoded_tracks"][0]["audio_sample_frames"] == len(masters[0]) // 4
                delivery = folder/"delivery.mp4"
                run(*wd, "-i", frag, "-c", "copy", "-movflags", "+faststart", delivery)
                assert hashes(delivery) == packets and [pcm(tool, delivery) for tool in (wd, ff)] == masters
            if codec in ("eac3", "opus", "vorbis"):
                # Preserve the aggregate duration while changing two individual
                # trun samples. A container-only extent check would pass.
                changed = bytearray(wire)
                at = changed.index(b"trun")
                assert int.from_bytes(changed[at+4:at+8], "big") == 0x701
                assert int.from_bytes(changed[at+8:at+12], "big") >= 2
                for word, delta in ((at+16, 1), (at+28, -1)):
                    changed[word:word+4] = (int.from_bytes(changed[word:word+4], "big") + delta).to_bytes(4, "big")
                bad = subprocess.run([args.wedeo, "inspect", "--verify", "--decoded-proof", "--json", "pipe:0"],
                                     input=changed, capture_output=True, timeout=30)
                assert bad.returncode and b"coded audio window" in bad.stderr, (codec, bad.stderr)
        # Reference movenc shortens the last Vorbis table duration as well
        # as its edit. Applying that tail twice drops 127 of these samples.
        source(wav, 16, 3, 577, 48000)
        run(*ff, "-i", wav, "-c:a", "libvorbis", "-q:a", "4", "-strict", "-1", classic)
        wire = run(*wd, "-i", classic, "-c", "copy", "-f", "mp4", "-")
        frag.write_bytes(wire)
        assert hashes(classic) == hashes(frag) and pcm(wd, classic) == pcm(wd, frag)
        assert len(pcm(wd, frag)) == 577 * 4
    print("Fresh MPEG, Dolby, Opus and Vorbis audio, packet copies, sample timing and fragment integrity checks passed.")



if __name__ == "__main__":
    main()
