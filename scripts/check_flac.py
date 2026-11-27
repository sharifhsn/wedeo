"""FLAC file/pipe and container qualification with independent PCM, MD5 and packet checks."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile


def run(*args, data=None):
    proc = subprocess.run(args, input=data, capture_output=True, timeout=90)
    if proc.returncode:
        raise RuntimeError(f"{args}: {proc.stderr.decode(errors='replace')}")
    return proc.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    wd, ff, probe = args.wedeo, args.oracle, args.oracle.with_name("ffprobe")

    def decode(path, fmt):
        return run(ff, "-v", "error", "-xerror", "-err_detect", "crccheck+explode", "-i", path,
                   "-map", "0:a:0", "-f", fmt, "-")

    def inspect_file(path):
        report = json.loads(run(probe, "-v", "error", "-select_streams", "a:0", "-show_data",
                                "-show_data_hash", "sha256", "-show_entries",
                                "stream=sample_rate,channels,channel_layout,bits_per_raw_sample,extradata:"
                                "packet=pts,dts,duration,pos,size,data_hash", "-of", "json", path))
        stream = report["streams"][0]
        info = bytes.fromhex("".join(line.split(": ")[1].split("  ")[0].replace(" ", "")
                                     for line in stream.pop("extradata").strip().splitlines()))
        assert len(info) == 34
        return stream, info, report["packets"]

    def timing(path):
        _, info, packets = inspect_file(path)
        return (int.from_bytes(info[:2], "big"), [(p["pts"], p["dts"], p["duration"]) for p in packets])

    def native_proof(path, pcm_hash, n, rate, ch, packets):
        report = json.loads(run(wd, "inspect", path, "--decoded-proof", "--max-packets", "1", "--json"))
        audio = [t for t in report["decoded_tracks"] if t["codec"] == "flac"]
        assert len(audio) == 1 and audio[0]["status"] == "decoded" and report["health"]["is_clean"]
        t = audio[0]
        assert (t["audio_sample_frames"], t["sample_rate"], t["channels"], t["canonical_format"],
                t["pcm_sha256"]) == (n, rate, ch, "s32le", pcm_hash), (path, t)
        assert report["verified_flac_frame_crcs"] == t["verified_flac_frame_crcs"] == len(packets)

    with tempfile.TemporaryDirectory() as name:
        d = Path(name)
        wav, extracted = d/"source.wav", d/"readback.wav"
        count = 0
        for bits, layout, ch, rate, n in [
            (16,"mono",1,16000,8193), (16,"stereo",2,44100,4608),
            (24,"2.1",3,48001,4609), (24,"5.1(side)",6,48000,9663),
            (32,"stereo",2,44100,8193), (32,"7.1",8,96000,9217),
        ]:
            fmt = f"s{bits}le"
            # Random full-width samples plus low-amplitude structure and deliberate edge words.
            rng = random.Random(bits + ch)
            width = bits // 8
            raw = bytearray(rng.randbytes(n*ch*width))
            for i in range(min(256,n)*ch):
                v = (i%17-8) if i%5 else (1<<(bits-1))-1 if i%2 else -(1<<(bits-1))
                raw[i*width:(i+1)*width] = v.to_bytes(width,"little",signed=True)
            raw = bytes(raw)
            run("ffmpeg", "-v", "error", "-y", "-f", fmt, "-ar", str(rate), "-ch_layout", layout,
                "-i", "pipe:0", "-c:a", "pcm_"+fmt, wav, data=raw)
            pcm_hash = hashlib.sha256(decode(wav, "s32le")).hexdigest()
            full_width = ["-strict", "experimental", "-bits_per_raw_sample", "32"] if bits == 32 else []
            for ext in ("flac","mka","mp4"):
                path = d/("own."+ext)
                run(wd, "ffmpeg", "-y", "-i", wav, "-c:a", "flac", *full_width, "-metadata", "title=Original title", path)
                stream, info, packets = inspect_file(path)
                assert decode(path,fmt) == raw, (bits,layout,n,path.suffix,len(decode(path,fmt)),len(raw))
                assert (int(stream["sample_rate"]),int(stream["channels"]),stream["channel_layout"],
                        int(stream["bits_per_raw_sample"])) == (rate,ch,layout,bits)
                assert int.from_bytes(info[10:18],"big") & ((1<<36)-1) == n
                assert info[18:] == hashlib.md5(raw).digest()
                native_proof(path,pcm_hash,n,rate,ch,packets)
                for pipe in (False, True):
                    run(wd, "ffmpeg", "-y", "-i", "pipe:0" if pipe else path, "-c:a", "pcm_"+fmt, extracted,
                        data=path.read_bytes() if pipe else None)
                    assert decode(extracted,fmt) == raw
                copy = d/"copy.flac"
                run(wd, "ffmpeg", "-y", "-i", path, "-c", "copy", copy)
                assert decode(copy,fmt) == raw
                _, copy_info, copied = inspect_file(copy)
                assert [p["data_hash"] for p in packets] == [p["data_hash"] for p in copied]
                assert copy_info[18:] == info[18:]
                changed = bytearray(path.read_bytes())
                largest = max(packets,key=lambda p:int(p["size"]))
                # For Matroska, ffprobe's pos refers to the Block payload, which includes EBML framing.
                if ext != "mka":
                    changed[int(largest["pos"])+int(largest["size"])-1] ^= 1
                    bad = d/("bad."+ext);bad.write_bytes(changed)
                    check = subprocess.run([wd,"inspect",bad,"--verify","--json"],capture_output=True,timeout=60)
                    assert check.returncode != 0 and b"CRC" in check.stderr, check.stderr
                count += 1
            # A nonseekable writer may leave the count and MD5 unspecified.
            streamed = run(wd, "ffmpeg", "-i", "pipe:0", "-c:a", "flac", *full_width, "-f", "flac", "pipe:1", data=wav.read_bytes())
            assert streamed[:4] == b"fLaC" and streamed[26:42] == bytes(16)
            assert int.from_bytes(streamed[18:26],"big") & ((1<<36)-1) == 0
            path = d/"streamed.flac";path.write_bytes(streamed)
            assert decode(path,fmt) == raw, (bits,layout,n,path.suffix,len(decode(path,fmt)),len(raw))
            # Independently encoded precision and 33-bit stereo side residuals.
            options = ["-strict","experimental","-bits_per_raw_sample","32","-frame_size","4096"] if bits==32 else []
            if bits==32 and ch==2:
                options += ["-ch_mode","mid_side"]
            ref = d/"reference.flac"
            run(ff,"-v","error","-y","-i",wav,"-c:a","flac",*options,ref)
            assert decode(ref,fmt)==raw
            _, _, pkts=inspect_file(ref)
            native_proof(ref,pcm_hash,n,rate,ch,pkts)
            if bits == 32 and ch == 8:
                # Independently authored 8192-sample frames with sync-like
                # byte sequences in the PCM. The structural reader must
                # locate both packets and keep all 9,217 source samples.
                large = d/"large.flac"
                run(ff,"-v","error","-y","-i",wav,"-c:a","flac","-strict","experimental",
                    "-bits_per_raw_sample","32","-frame_size","8192",large)
                run(wd,"ffmpeg","-y","-i",large,"-c:a","pcm_s32le",extracted)
                assert decode(extracted,"s32le")==raw
                boxed = d/"large.mkv"
                run(wd,"ffmpeg","-y","-i",large,"-c","copy",boxed)
                assert len(inspect_file(boxed)[2]) == 2 and decode(boxed,"s32le")==raw
        # Exercise every full-width subframe strategy: constant, predictive
        # with and without wasted low bits, and verbatim for high entropy.
        for values, kind in [([-2147483648]*4103, "constant"),
                             ([((i-2050)*319)<<8 for i in range(4103)], "wasted"),
                             ([(i-2049)**2-137 for i in range(4103)], "predictor")]:
            signal=struct.pack(f"<{len(values)}i",*values)
            run("ffmpeg","-v","error","-y","-f","s32le","-ar","44100","-ac","1",
                "-i","pipe:0","-c:a","pcm_s32le",wav,data=signal)
            coded=d/(kind+".flac")
            run(wd,"transcode","-y","-i",wav,"--audio","flac","-o",coded)
            assert decode(coded,"s32le")==signal
            _, _, records=inspect_file(coded)
            native_proof(coded,hashlib.sha256(signal).hexdigest(),len(values),44100,1,records)
            frame=coded.read_bytes()[int(records[0]["pos"]):]
            # First frame number is zero. Header has an explicit block-size
            # suffix and a CRC-8 byte, followed by the first subframe header.
            start=6+{6:1,7:2}.get(frame[2]>>4,0)
            subframe=frame[start]
            if kind=="constant": assert subframe==0
            else: assert 8<=subframe>>1<=12 and bool(subframe&1)==(kind=="wasted")
        # A one-sample last FLAC frame becomes shorter than a Matroska tick.
        # It still needs a nonzero MP4 sample-table duration to remain accessible.
        n=8193;raw=random.Random(892).randbytes(n*4)
        run(ff,"-v","error","-y","-f","s16le","-ar","48000","-ac","2","-i","pipe:0","-c:a","flac",
            "-frame_size","4096",ref,data=raw)
        src=d/"tiny-tail.mkv";out=d/"tail.mp4"
        run(ff,"-v","error","-y","-i",ref,"-c","copy",src)
        run(wd,"ffmpeg","-y","-i",src,"-c","copy",out)
        expected=inspect_file(src)[2];actual=inspect_file(out)[2]
        assert [p["data_hash"] for p in actual] == [p["data_hash"] for p in expected] and len(actual)==3
        assert decode(out,"s16le")==raw and int(actual[-1]["duration"])>0
        # Preserve ancillary data across native stream copy. A custom
        # application record is independent of the rewritten tag and MD5.
        original = ref.read_bytes()
        payload = b"WdQA" + bytes(range(19))
        app = bytes([2]) + len(payload).to_bytes(3, "big") + payload
        enriched = d/"application.flac"
        enriched.write_bytes(original[:42] + app + original[42:])
        copied = d/"application-copy.flac"
        run(wd,"ffmpeg","-y","-i",enriched,"-c","copy","-metadata","title=Roundtrip",copied)
        assert app in copied.read_bytes() and decode(copied,"s16le")==raw
        tags=json.loads(run(probe,"-v","error","-show_entries","format_tags=title","-of","json",copied))
        assert tags["format"]["tags"]["title"]=="Roundtrip"
        # An empty stream and exact block boundaries must finalize a real count and digest.
        for size in (0, 1, 15, 16, 4608, 4609):
            data = bytes([53, 19]) * size
            run(ff,"-v","error","-y","-f","s16le","-ar","48000","-ac","1","-i","pipe:0",wav,data=data)
            run(wd,"ffmpeg","-y","-i",wav,"-c:a","flac",copied)
            header = copied.read_bytes()[:42]
            assert header[26:42] == hashlib.md5(data).digest() and decode(copied,"s16le")==data
        # FLAC frame geometry in fftools follows the first decoded block.
        # A wrong block size can move or erase a real timestamp gap even
        # when the entire decoded PCM stream still compares equal.
        for ext, block in [("mkv", 256), ("mkv", 1000), ("mkv", 4096),
                           ("wav", 4096), ("mp4", 1024)]:
            source = d / ("timed." + ext)
            raw = random.Random(block).randbytes((4 * block + 37) * 2)
            options = ["-af", f"asetnsamples=n={block}:p=0,asetpts=PTS+0.025/TB*gte(N\\,{2*block})"] if ext == "mkv" else []
            run("ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", "48000", "-ac", "1", "-i", "pipe:0",
                *options, "-c:a", "pcm_s16le", *(["-movflags", "+faststart"] if ext == "mp4" else []),
                source, data=raw)
            reference = d / "clock-ref.mp4"
            run(ff, "-v", "error", "-y", "-i", source, "-c:a", "flac", reference)
            expected = timing(reference)
            assert expected[0] == block and decode(reference, "s16le") == raw
            for pipe in (False, True):
                run(wd, "ffmpeg", "-y", "-i", "pipe:0" if pipe else source, "-c:a", "flac", out,
                    data=source.read_bytes() if pipe else None)
                assert timing(out) == expected and decode(out, "s16le") == raw, (ext, block, pipe)
        print(f"{count} lossless codec/container combinations matched full PCM, STREAMINFO MD5, "
              "decoded S32 proof and CRC coverage. File/pipe, copy, one-sample tail and 10 FLAC timing checks passed.")


if __name__ == "__main__":
    main()
