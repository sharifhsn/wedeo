"""Encode AC-3 through both CLIs and independently check signal, packet clocks and delay."""
import argparse
import array
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import wave
from check_ac3 import run, sample_array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    ff, wd = args.oracle, args.wedeo

    def encode_pair(source, directory, ext, options):
        products = [directory / f"{name}.{ext}" for name in ("reference", "native")]
        for command, output in zip(([ff, "-v", "error"], [wd, "ffmpeg"]), products):
            run(*command, "-y", "-i", source, "-c:a", "ac3", *options, output)
        return products

    def read(path):
        force = ["-f", "ac3"] if path.suffix == ".ac3" else []
        return run(ff, "-v", "error", "-xerror", "-err_detect", "crccheck+explode",
                   *force, "-i", path, "-f", "f32le", "-")

    def packet_info(path):
        force = ["-f", "ac3"] if path.suffix == ".ac3" else []
        return json.loads(run(ff.with_name("ffprobe"), "-v", "error", *force, "-show_entries",
                              "stream=sample_rate,channels,channel_layout,bit_rate,time_base:"
                              "packet=pts,dts,duration,size:packet_side_data=skip_samples,discard_padding",
                              "-of", "json", path))

    def make_wav(path, raw, rate, layout):
        run(ff, "-v", "error", "-y", "-f", "s16le", "-ar", str(rate), "-ch_layout", layout,
            "-i", "pipe:0", "-c:a", "pcm_s16le", path, data=raw)

    with tempfile.TemporaryDirectory() as name:
        d = Path(name)
        src = d / "source.wav"
        max_deficit = 0
        for layout, channels, rate, kbps in [
            ("mono", 1, 32000, 96), ("stereo", 2, 44100, 192), ("stereo", 2, 48000, 192),
            ("2.1", 3, 48000, 256), ("3.0", 3, 48000, 256), ("5.1(side)", 6, 48000, 448),
        ]:
            n = 11057
            rng = random.Random(338)
            samples = array.array("h")
            lfe = 2 if layout == "2.1" else 3 if channels == 6 else -1
            for i in range(n):
                for ch in range(channels):
                    v = (8500 * math.sin(2*math.pi*71*i/rate) if ch == lfe else
                         6000 * math.sin(2*math.pi*(300+122*ch)*i/rate) + rng.randrange(-2900,2901))
                    samples.append(round(v))
            if sys.byteorder != "little":
                samples.byteswap()
            raw = samples.tobytes()
            make_wav(src, raw, rate, layout)
            products = encode_pair(src, d, "ac3", ["-b:a", str(kbps*1000)])
            assert packet_info(products[0]) == packet_info(products[1]), (rate, layout)
            scores = []
            original = sample_array("h", raw)
            for path in products:
                floats = sample_array("f", read(path))
                assert len(floats) == channels * 1536 * ((n+256+1535)//1536)
                aligned = floats[256*channels:(256+n)*channels]
                spectrum = []
                for ch in range(channels):
                    signal = [v/32768 for v in original[ch::channels]]
                    err = sum((v-w)**2 for v,w in zip(signal,aligned[ch::channels]))
                    spectrum.append(10*math.log10(sum(v*v for v in signal)/err))
                scores.append(spectrum)
            deficit = max(a-b for a,b in zip(*scores))
            max_deficit = max(max_deficit, deficit)
            assert min(scores[1]) > 7 and deficit < 1.5, (rate, layout, scores)
        # Mid/side coding must retain a correlated and an anti-phase stereo tone.
        for sign in (-1, 1):
            signal = [round(9600 * math.sin(2*math.pi*2700*i/48000) +
                            2500 * math.sin(2*math.pi*11901*i/48000)) for i in range(12291)]
            raw = b"".join(v.to_bytes(2, "little", signed=True) +
                           (sign*v).to_bytes(2, "little", signed=True) for v in signal)
            make_wav(src, raw, 48000, "stereo")
            ref, own = encode_pair(src, d, "ac3", [])
            assert int(packet_info(own)["streams"][0]["bit_rate"]) == 192000
            for path in (ref, own):
                pcm = sample_array("f", read(path))[512:512+len(signal)*2]
                assert max(abs(l-sign*r) for l,r in zip(pcm[::2], pcm[1::2])) < 5e-5
                source = [v / 32768 for v in signal]
                assert 10*math.log10(sum(v*v for v in source) /
                                     sum((v-sample)**2 for v,sample in zip(source,pcm[::2]))) > 40
        # Both sides of the analysis-delay and frame boundaries, including
        # a fully populated input frame whose last 256 samples need draining.
        for n in (1, 255, 256, 257, 1024, 1279, 1280, 1281, 1535, 1536, 1537, 3073):
            raw = b"".join((1000+(i*171)%10000).to_bytes(2,"little") for i in range(n))
            make_wav(src, raw, 44100, "mono")
            for ext in ("ac3","mp4","mov","mkv"):
                ref, own = encode_pair(src, d, ext, ["-b:a","96000"])
                assert packet_info(own) == packet_info(ref), (n,ext)
                ref_pcm = read(own)
                assert len(ref_pcm) == len(read(ref)), (n,ext)
                decoded = d/"native-readback.wav"
                run(wd, "ffmpeg", "-y", "-i", own, "-c:a", "pcm_f32le", decoded)
                expected = 1536*((n+256+1535)//1536) if ext=="ac3" else n
                if ext == "mkv":
                    # If CodecDelay and DiscardPadding share a packet, FFmpeg's
                    # demux layer replaces the latter. Check that interface and
                    # the independent native short-presentation contract.
                    assert len(read(decoded)) == len(ref_pcm), (n, "FFmpeg Matroska sample count")
                    run(wd, "transcode", "-y", "-i", own, "--audio", "pcm_f32le", "-o", decoded)
                assert len(read(decoded)) == 4*expected, (n, ext, "native sample count")
        # Ordinary RIFF PCM often has a channel count and no speaker mask.
        # Check FFmpeg's layout defaults and the implicit 6.1/7.1 downmix.
        for channels in (3, 4, 5, 6, 7, 8):
            with wave.open(str(src), "wb") as wav:
                wav.setparams((channels, 2, 48000, 0, "NONE", ""))
                wav.writeframes(random.Random(channels).randbytes(3901*channels*2))
            ref, own = encode_pair(src, d, "ac3", [])
            assert packet_info(own) == packet_info(ref), (channels, "default layout and bitrate")
            assert len(read(own)) == len(read(ref))
        # Automatic selection and explicit unsupported sample rates have
        # different FFmpeg semantics. Also verify quantization of bit rates.
        for rate, requested, expected in [(8000,17000,(32000,32000)), (22050,191001,(32000,192000)),
                                          (96000,940000,(48000,640000))]:
            make_wav(src, b"\x12\x01"*2001, rate, "mono")
            ref, own = encode_pair(src, d, "ac3", ["-b:a",str(requested)])
            for path in (own, ref):
                stream = packet_info(path)["streams"][0]
                assert (int(stream["sample_rate"]),int(stream["bit_rate"])) == expected
        for command in ([ff, "-v", "error"], [wd, "ffmpeg"]):
            result = subprocess.run([*command, "-y", "-i", src, "-ar", "16000", "-c:a", "ac3", d/"bad.ac3"],
                                    capture_output=True, timeout=60)
            assert result.returncode != 0
        print(f"Six matched-bitrate signal cases; maximum per-channel SNR deficit {max_deficit:.2f} dB. "
              "48 short-file packet/timing comparisons, negotiation and rejection controls passed.")


if __name__ == "__main__":
    main()
