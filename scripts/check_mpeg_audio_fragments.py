"""Check physical MPEG audio packets and exact decoded presentation on streamed MP4."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from check_ac3 import run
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
    print("Fresh AAC and MPEG audio, file and pipe EOS, packet copies, repeat copies and incomplete fragment checks passed.")



if __name__ == "__main__":
    main()
