"""Check AAC-LC encoding, ADTS stream copy and presentation trimming against FFmpeg."""
import argparse
import array
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from check_ac3 import run, sample_array


def signal(n, rate, channels, lfe=None):
    rng = random.Random(77)
    bass = lfe if isinstance(lfe, dict) else {lfe:61}
    return array.array("h", (
        round(8500 * math.sin(i * math.tau * bass.get(ch, 281 + ch * 137) / rate)
              + (0 if ch in bass else rng.randrange(-700, 701)))
        for i in range(n) for ch in range(channels)))


def swapped(samples):
    data = array.array("h", samples)
    data.byteswap()
    return data.tobytes()


def rejected(args, phrase, data=None):
    proc = subprocess.run(args, input=data, capture_output=True, timeout=30)
    assert proc.returncode and phrase in proc.stderr, (proc.returncode,proc.stderr)



def snr(expected, actual):
    assert len(expected) == len(actual) and expected
    signal_power = sum(x*x for x in expected)
    noise = sum((a-b)**2 for a, b in zip(expected, actual))
    return 10 * math.log10(signal_power / noise) if noise else math.inf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    native, ff = args.wedeo.resolve(), args.oracle.resolve()
    ref = [ff, "-v", "error", "-xerror", "-y"]

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        wav, out, extracted, reference = [d/n for n in ["in.wav", "out", "decoded.wav", "ref"]]

        def source(n, rate, channels, layout, lfe=None):
            pcm = signal(n, rate, channels, lfe)
            run(*ref, "-f", "s16le", "-ar", str(rate), "-ch_layout", layout, "-i", "pipe:0",
                "-c:a", "pcm_s16le", wav, data=pcm.tobytes() if sys.byteorder == "little" else swapped(pcm))
            return pcm

        def read(path, input_format=None):
            demux = ["-f", input_format] if input_format else []
            return sample_array("h",run(*ref, *demux, "-i", path, "-map", "0:a:0", "-f", "s16le", "-"))

        def clocks(path):
            result = json.loads(run(ff.with_name("ffprobe"), "-v", "error", "-show_entries",
                                "packet=pts,dts,duration:packet_side_data=skip_samples,discard_padding:"
                                "stream=sample_rate,channels,channel_layout,time_base,start_pts",
                                "-show_packets", "-of", "json", path))
            return (result["streams"], [
                (p.get("pts"),p.get("dts"),p.get("duration"),
                 [(s.get("skip_samples"),s.get("discard_padding")) for s in p.get("side_data_list",[])])
                for p in result["packets"]])

        cases = [(16000,1,"mono"),(44100,2,"stereo"),(48000,3,"3.0"),(48000,4,"4.0"),
                 (44100,5,"5.0"),(48000,6,"5.1"),(48000,5,"5.0(side)"),
                 (48000,6,"5.1(side)"),(44100,3,"3.0(back)"),(48000,4,"quad"),(48000,4,"quad(side)"),
                 (48000,6,"6.0"),(48000,6,"hexagonal"),(48000,7,"6.1"),
                 (48000,7,"6.1(back)"),(48000,7,"7.0"),(48000,7,"7.0(front)"),
                 (48000,8,"7.1"),(48000,8,"7.1(wide)"),(48000,8,"7.1(wide-side)"),(48000,3,"2.1"),(48000,4,"3.1"),
                 (48000,5,"4.1"),(48000,6,"6.0(front)"),(48000,7,"6.1(front)"),(48000,8,"octagonal"),(48000,8,"5.1.2"),(48000,8,"5.1.2(back)"),
                 (48000,10,"5.1.4"),(48000,10,"7.1.2"),(48000,12,"7.1.4"),(48000,14,"9.1.4"),
                 (48000,12,"5.1.6"),(48000,14,"7.1.6")]
        for rate,ch,layout in cases:
            n = rate//4 + 37
            lfe = 2 if layout in ("2.1","6.1(front)") else 3 if ".1" in layout else None
            pcm = source(n,rate,ch,layout,lfe)
            for fmt in ("mp4","matroska","adts"):
                opts = ["-i",wav,"-c:a","aac","-f",fmt]
                run(native,"ffmpeg","-y",*opts,out)
                # FFmpeg uses channel configuration 12 for standard boxed 7.1.
                # ADTS has a three-bit field; request its explicit speaker map.
                pce_opts = ["-aac_pce","1"] if ch >= 7 and fmt == "adts" else []
                run(*ref,*opts,*pce_opts,reference)
                actual = read(out)
                oracle = read(reference)
                assert len(actual) == len(oracle), (layout,fmt,len(actual),len(oracle))
                start = 1024*ch if fmt == "adts" else 0
                aligned = actual[start:start+n*ch]
                quality = [snr(pcm[c::ch],aligned[c::ch]) for c in range(ch)]
                assert min(quality)>12, (layout,fmt,quality)
                native_clocks, ref_clocks = clocks(out), clocks(reference)
                # aacenc.c declares side-surround pairs as back pairs in its PCE.
                assert native_clocks[0][0].pop("channel_layout") == layout
                reference_layout = ref_clocks[0][0].pop("channel_layout")
                aliases = {"5.1.2":"5.1.2(back)",
                           "5.1.4":"10 channels (FL+FR+FC+LFE+BL+BR+TFL+TFR+TBL+TBR)",
                           "5.1.6":"12 channels (FL+FR+FC+LFE+BL+BR+TC+TFL+TFC+TFR+TBL+TBR)",
                           "6.0(front)":"6 channels (FL+FR+BL+BR+FLC+FRC)",
                           "6.1(front)":"7 channels (FL+FR+LFE+BL+BR+FLC+FRC)", "6.0":"hexagonal", "6.1":"6.1(back)", "7.1(wide-side)":"7.1(wide)",
                           "7.0(front)":"7 channels (FL+FR+FC+BL+BR+FLC+FRC)"}
                assert reference_layout in (layout, aliases.get(layout,layout.removesuffix("(side)"))), (layout,fmt,reference_layout)
                assert native_clocks == ref_clocks, (layout,fmt,native_clocks,ref_clocks)
                if fmt == "mp4" and layout in ("mono", "stereo", "3.0", "4.0", "5.0", "5.1"):
                    opts = ["-v", "error", "-show_entries", "stream=extradata_size,extradata_hash",
                            "-show_data_hash", "sha256", "-of", "json"]
                    configs = [json.loads(run(ff.with_name("ffprobe"), *opts, p))["streams"][0]
                               for p in (out, reference)]
                    assert configs[0] == configs[1] and configs[0]["extradata_size"] == 5, configs
                run(native,"ffmpeg","-y","-i",out,"-c:a","pcm_s16le",extracted)
                recovered = read(extracted)
                agreement = [snr(actual[c::ch],recovered[c::ch]) for c in range(ch)]
                assert min(agreement)>75, (layout,fmt,agreement)
                print(layout, fmt, "decoded frames",len(actual)//ch,"source SNR",round(min(quality),1),
                      "decoder SNR",round(min(agreement),1),flush=True)

        # An ordinary WAVE mask cannot name these extended speakers. Start
        # from an independently encoded PCE and compare actual ordered planes.
        for layout,ch,bass in [("7.2.3",12,{3:61,11:89}),("9.1.6",16,{3:61})]:
            n = 12289
            pcm = signal(n,48000,ch,bass)
            run(*ref,"-f","s16le","-ar","48000","-ch_layout",layout,"-i","pipe:0",
                "-c:a","aac","-f","mp4",reference,data=pcm.tobytes() if sys.byteorder=="little" else swapped(pcm))
            decoded = read(reference)
            run(native,"ffmpeg","-y","-i",reference,"-c:a","pcm_s16le",extracted)
            actual = read(extracted)
            assert len(decoded)==len(actual)==n*ch
            assert min(snr(decoded[c::ch],actual[c::ch]) for c in range(ch))>70
            for fmt in ("mp4","matroska","adts"):
                run(native,"ffmpeg","-y","-i",reference,"-c:a","aac","-f",fmt,out)
                meta,_ = clocks(out)
                assert meta[0]["channel_layout"]==layout
                raw = read(out)
                start = 1024*ch if fmt=="adts" else 0
                actual = raw[start:start+n*ch]
                assert min(snr(decoded[c::ch],actual[c::ch]) for c in range(ch))>12
        print("Extended PCE decode and six re-encodes passed")
        for layout,ch in [("mono",1),("5.1(side)",6),("2.1",3),("quad",4),("7.1",8)]:
            source(13017,48000,ch,layout,2 if layout=="2.1" else 3 if ch==6 else None)
            run(*ref,"-i",wav,"-c:a","aac","-aac_pce","1","-f","mp4",reference)
            expected = run(*ref,"-i",reference,"-c:a","copy","-f","adts","-")
            got = run(native,"ffmpeg","-i",reference,"-c:a","copy","-f","adts","-")
            assert got == expected, (layout,len(expected),len(got))
            recopy = run(native,"ffmpeg","-i","-","-c:a","copy","-f","adts","-",data=got)
            assert recopy == got
            out.write_bytes(got)
            original = read(out)
            run(native,"ffmpeg","-y","-i",out,"-c:a","pcm_s16le",extracted)
            recovered = read(extracted)
            scores = [snr(original[c::ch],recovered[c::ch]) for c in range(ch)]
            assert min(scores)>75, (layout,scores)
            print(layout, "ADTS copy bytes", len(got), "decoder SNR",round(min(scores),1),flush=True)

        for layout, ch in [("mono", 1), ("2.1", 3), ("7.0", 7), ("7.1", 8)]:
            for n in (1,1023,1024,1025,2048,2049):
                source(n,48000,ch,layout,2 if ch == 3 else 3 if ch == 8 else None)
                for fmt in ("adts","matroska","mp4"):
                    opts = ["-i",wav,"-c:a","aac","-f",fmt]
                    run(native,"ffmpeg","-y",*opts,out)
                    pce = ["-aac_pce","1"] if ch >= 7 and fmt == "adts" else []
                    run(*ref,*opts,*pce,reference)
                    run(native,"ffmpeg","-y","-i",out,"-c:a","pcm_s16le",extracted)
                    demux = "aac" if fmt == "adts" else None
                    expected = len(read(reference, demux))
                    assert len(read(out, demux)) == len(read(extracted)) == expected, (layout,n,fmt,expected)
        print("72 EOS/priming controls passed")
        # Identical PCM has a sample clock in WAV and a millisecond clock in
        # Matroska. Both encoded movies must end on the exact last sample.
        carrier = d/"pcm.mkv"
        for n in (17449,17472,17477,17495):
            source(n,48000,8,"7.1",3)
            run(*ref,"-i",wav,"-c:a","copy",carrier)
            for rate in (44100,48000):
                opts = ["-i",carrier,"-ar",str(rate),"-c:a","aac","-f","mp4"]
                run(native,"ffmpeg","-y",*opts,out)
                run(*ref,*opts,reference)
                assert clocks(out) == clocks(reference)
                native_pcm = read(out)
                assert len(native_pcm) == len(read(reference))
                run(native,"ffmpeg","-y","-i",wav,*opts[2:],extracted)
                assert read(extracted) == native_pcm
        # The input packet clock has an intentional gap after two PCM blocks.
        # The audio samples stay in order while the MP4 timestamps retain the gap.
        source(17477,48000,8,"7.1",3)
        for gap_ms in (25,333):
            run(*ref,"-i",wav,"-af",f"asetpts=PTS+{gap_ms}/1000/TB*gte(N\\,8192)",
                "-c:a","pcm_s16le",carrier)
            for codec in ("aac","alac"):
                opts = ["-i",carrier,"-c:a",codec,"-f","mp4"]
                run(native,"ffmpeg","-y",*opts,out)
                run(*ref,*opts,reference)
                assert clocks(out) == clocks(reference), (gap_ms,codec)
                assert len(read(out)) == len(read(reference))
        print("Eight sample-clock and four explicit timestamp-gap comparisons passed")
        pcm = source(48037,48000,2,"stereo")
        for bitrate in (64000,128000,240000):
            run(native,"ffmpeg","-y","-i",wav,"-c:a","aac","-b:a",str(bitrate),"-f","adts",out)
            actual = read(out)
            coded_bitrate = out.stat().st_size*8*48000/(len(actual)//2)
            assert bitrate*.80 < coded_bitrate < bitrate*1.20, (bitrate,coded_bitrate)
            aligned = actual[2048:2048+len(pcm)]
            scores = [snr(pcm[c::2],aligned[c::2]) for c in range(2)]
            assert min(scores) > 20, (bitrate, scores)
            if bitrate <= 128000:
                run(*ref, "-i", wav, "-c:a", "aac", "-b:a", str(bitrate), "-f", "adts", reference)
                ref_pcm = read(reference)[2048:2048+len(pcm)]
                ref_scores = [snr(pcm[c::2],ref_pcm[c::2]) for c in range(2)]
                assert max(r-s for r,s in zip(ref_scores,scores)) < 2.5, (bitrate, ref_scores, scores)
        print("Three requested bitrates produced independently decodable stereo audio")
        # Guard the shared surround budget with a full second of distinct tones.
        for layout,ch in [("5.1",6),("7.1",8)]:
            pcm = source(48037,48000,ch,layout,3)
            scores = []
            for encoder in ([native,"ffmpeg","-y"],ref):
                run(*encoder,"-i",wav,"-c:a","aac","-b:a","384000","-f","mp4",out)
                actual = read(out)
                scores.append(min(snr(pcm[c::ch],actual[c::ch]) for c in range(ch)))
            assert scores[0] > 22 and scores[1] - scores[0] < 2.5, (layout,scores)

        # Exercise the low-frequency element separately from stereo cross-talk.
        # A 61 Hz tone must survive. A 2 kHz tone must be removed by the LFE filter.
        for frequency in (61,2000):
            n = 12037
            pcm = array.array("h",(round(10000*math.sin(i*math.tau*frequency/48000)) if c==2 else 0
                                   for i in range(n) for c in range(3)))
            run(*ref,"-f","s16le","-ar","48000","-ch_layout","2.1","-i","pipe:0",wav,
                data=pcm.tobytes() if sys.byteorder == "little" else swapped(pcm))
            for encoder in ([native,"ffmpeg","-y"],ref):
                run(*encoder,"-i",wav,"-c:a","aac","-f","mp4",out)
                actual = read(out)
                assert len(actual)==len(pcm) and not any(actual[0::3]) and not any(actual[1::3])
                steady = actual[2048*3+2:(n-2048)*3:3]
                if frequency==61:
                    assert snr(pcm[2048*3+2:(n-2048)*3:3],steady)>24
                else:
                    assert max(map(abs,steady)) < 30
        print("Isolated LFE passband, stopband and surround quality comparisons passed")
        # Scope private AAC options to output audio ordinals, with the last
        # matching option winning. Inspect the bitstream map after remuxing.
        source(12037,48000,2,"stereo")
        maps = ["-i",wav,"-i",wav,"-map","0:a","-map","1:a","-c:a","aac",
                "-aac_pce","1","-aac_pce:a:0","0","-profile:a","aac_main","-profile:a","aac_low","-f","mp4"]
        for encoder, target in [([native,"ffmpeg","-y"],out),(ref,reference)]:
            run(*encoder,*maps,target)
            for i, channel_config in enumerate([2,0]):
                data = run(*ref,"-i",target,"-map",f"0:a:{i}","-c:a","copy","-f","adts","pipe:1")
                assert (((data[2] & 1) << 2) | (data[3] >> 6)) == channel_config
                assert run(*ref,"-f","aac","-i","pipe:0","-f","s16le","pipe:1",data=data)
        # Noise substitution is content-dependent. Use seeded broadband PCM so
        # the PNS switch actually changes the payload, and MPEG-2 LC suppresses it.
        rng = random.Random(19)
        noise = array.array("h", (rng.randrange(-16000,16001) for _ in range(24576)))
        run(*ref,"-f","s16le","-ar","48000","-ac","1","-i","pipe:0",wav,
            data=noise.tobytes() if sys.byteorder == "little" else swapped(noise))
        for encoder in ([native,"ffmpeg","-y"],ref):
            def encode_noise(*options):
                return run(*encoder,"-i",wav,"-c:a","aac","-b:a","32000",*options,"-f","adts","pipe:1")
            enabled, disabled = encode_noise("-aac_pns","1"), encode_noise("-aac_pns","0")
            assert enabled != disabled and encode_noise() == enabled
            assert encode_noise("-profile:a","mpeg2_aac_low","-aac_pns","1") == disabled
        for profile in ("aac_he","aac_main","bogus"):
            rejected([native,"ffmpeg","-y","-i",wav,"-c:a","aac","-profile:a",profile,"-f","mp4",out],
                     b"unsupported AAC encoder profile")
        source(10009,48000,2,"FL+FC")
        rejected([native,"ffmpeg","-y","-i",wav,"-c:a","aac","-f","mp4",out],
                 b"unsupported AAC program configuration")
        source(10007,48000,1,"mono")
        rejected([native,"ffmpeg","-y","-i",wav,"-ar","47999","-c:a","aac","-f","mp4",out],
                 b"indexed AAC rate")
        # The first ADTS frame must carry a PCE when channel_configuration is zero.
        run(*ref,"-i",wav,"-c:a","aac","-aac_pce","1","-f","adts",out)
        pce_adts = out.read_bytes()
        first_size = ((pce_adts[3] & 3)<<11) | (pce_adts[4]<<3) | (pce_adts[5]>>5)
        copy = [native,"ffmpeg","-i","-","-c:a","copy","-f","adts","-"]
        rejected(copy,b"missing initial program configuration",pce_adts[first_size:])
        source(10007,44100,2,"stereo")
        run(*ref,"-i",wav,"-c:a","aac","-f","adts",out)
        rejected(copy,b"configuration changed",pce_adts+out.read_bytes())
        print("Unsupported layout, nonindexed rate, missing PCE and changing-stream controls passed")


if __name__ == "__main__":
    main()
