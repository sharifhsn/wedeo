"""Check AAC access units, transport bytes, clocks and native PCM through LOAS/LATM."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from check_ac3 import run, sample_array
from check_alac import source


def frames(wire):
    pos = 0
    while pos < len(wire):
        header = int.from_bytes(wire[pos:pos+3], "big")
        assert header >> 13 == 0x2b7
        size = 3 + (header & 8191)
        assert size > 3 and pos + size <= len(wire)
        yield wire[pos:pos+size]
        pos += size


def length_value(n):
    size = max(1, (n.bit_length()+7)//8)
    return f"{size-1:02b}{n:0{size*8}b}"


def frame(bits):
    bits += "0" * (-len(bits) % 8)
    body = int(bits, 2).to_bytes(len(bits)//8, "big")
    assert 0 < len(body) < 8192
    return (0x56e000 | len(body)).to_bytes(3, "big") + body


def version_one(adts):
    # Explicit ASC length, fixed-size AUs and eight ancillary bits per frame.
    pos = 0
    result = bytearray()
    while pos < len(adts):
        header = adts[pos:pos+7]
        size = ((header[3] & 3) << 11) | (header[4] << 3) | (header[5] >> 5)
        au = adts[pos+7:pos+size]
        pos += size
        assert 0 < len(au) < 512 and header[1]&1
        config = ((header[2] >> 6) + 1) << 11 | (header[2] >> 2 & 15) << 7 | ((header[2]&1)*4 + (header[3]>>6)) << 3
        payload = "".join(f"{b:08b}" for b in au)
        result.extend(frame("010"+length_value(0)+"1"+"0"*13+length_value(16)+
                            f"{config:016b}001{len(au):09b}1"+length_value(8)+"0"+payload+"10100101"))
    return bytes(result)


def padded_adts(wire, payload_size):
    """Prepend legal ancillary data stream elements to one real AAC frame."""
    header = bytearray(wire[:7])
    size = ((header[3] & 3) << 11) | (header[4] << 3) | (header[5] >> 5)
    au = wire[7:size]
    extra = payload_size - len(au)
    fill = bytearray()
    while extra:
        piece = min(extra, 512)
        if extra - piece == 1 or piece == 257:
            piece -= 2
        assert piece >= 2
        if piece >= 258:
            fill.extend(bytes([0x80, 255, piece - 258]) + bytes(piece - 3))
        else:
            fill.extend(bytes([0x80, piece - 2]) + bytes(piece - 2))
        extra -= piece
    total = payload_size + 7
    header[3] = (header[3] & 0xfc) | (total >> 11)
    header[4] = (total >> 3) & 255
    header[5] = (header[5] & 31) | ((total & 7) << 5)
    return bytes(header + fill + au)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    args = parser.parse_args()
    wd = [args.wedeo, "ffmpeg", "-y"]
    ff = [args.oracle, "-v", "error", "-y"]
    fp = [args.oracle.with_name("ffprobe"), "-v", "error"]
    wp = [args.wedeo, "ffprobe"]

    def decode(tool, path, data=None):
        return run(*tool, "-i", path, "-f", "s16le", "-", data=data)

    def probe(tool, path, data=None):
        return json.loads(run(*tool, "-show_packets", "-show_data_hash", "sha256", "-show_entries",
                              "stream=codec_name,sample_rate,channels,channel_layout,time_base,start_pts,duration_ts:"
                              "format=format_name,duration:packet", "-of", "json", path, data=data))

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wav, movie, adts, ref, out = [root/n for n in ("in.wav", "in.m4a", "in.aac", "ref.latm", "out.loas")]
        for rate, mask, count, interval in [(8000, 4, 9, 1), (44100, 3, 88237, 20),
                                           (32000, 0x3f, 33017, 3), (48000, 0x63f, 2037, 65535)]:
            source(wav, 16, mask, count, rate)
            run(*ff, "-i", wav, "-c:a", "aac", "-f", "mp4", movie)
            if mask != 0x63f:
                run(*ff, "-i", movie, "-c:a", "copy", "-f", "adts", adts)
            run(*ff, "-i", movie, "-c:a", "copy", "-smc-interval", str(interval), "-f", "latm", ref)
            wire = ref.read_bytes()
            raw = decode(wd, ref if mask == 0x63f else adts)
            oracle_pcm = decode([*ff,"-f","loas"], ref)
            assert len(raw) == len(oracle_pcm) and any(raw), (rate, len(raw), len(oracle_pcm))
            assert max(abs(x-y) for x,y in zip(sample_array("h",raw), sample_array("h",oracle_pcm))) <= 2, rate
            n = len(list(frames(wire)))
            source_aus = [v["data_hash"] for v in probe(fp, movie)["packets"]]
            for pipe in (False, True):
                path, data = ("pipe:0", wire) if pipe else (ref, None)
                assert decode(wd, path, data) == raw
                actual = probe(wp, path, data)
                expected = probe([*fp,"-f","loas"], path, data)
                assert actual == expected, (rate, actual["streams"], expected["streams"],
                        next(((x,y) for x,y in zip(actual["packets"],expected["packets"]) if x!=y), None))
                copy = run(*wd, "-i", path, "-c:a", "copy", "-f", "latm", "pipe:1", data=data)
                assert copy == wire, (rate, "LATM copy")
                dest = root/"decoded.m4a"
                run(*wd, "-i", path, "-c:a", "copy", dest, data=data)
                assert decode(ff, dest) == oracle_pcm
                copied_aus = [v["data_hash"] for v in probe(fp, dest)["packets"]]
                assert len(copied_aus) == n and copied_aus == source_aus
            run(*wd, "-i", movie, "-c:a", "copy", "-smc-interval", str(interval), out)
            assert out.read_bytes() == wire, (rate, "fresh wrapping")
            run(*wd, "-i", wav, "-c:a", "aac", out)
            encoded = decode([*ff,"-f","loas"], out)
            native = decode(wd, out)
            assert len(native) == len(encoded) and any(native), rate
            e, a = sample_array("h", encoded), sample_array("h", native)
            assert max(abs(x-y) for x,y in zip(e,a)) <= 2, rate
            if rate == 44100:
                # Use a low bitrate to fit the 9-bit fixed payload-length field.
                run(*ff, "-i", wav, "-c:a", "aac", "-b:a", "64000", "-f", "adts", adts)
                alternate = version_one(adts.read_bytes())
                out.write_bytes(alternate)
                assert decode(wd, out) == decode(wd, adts)
                assert decode(ff, out) == decode(ff, adts)
                assert run(*wd, "-i", out, "-c:a", "copy", "-f", "latm", "-") == alternate
            print(f"{rate} Hz / {mask.bit_count()} channels: {n} LOAS packet records, file/pipe PCM and MP4 payload hashes passed")
        # A confirmed in-band SBR/PS extension must survive a nondefault
        # configuration cadence even when the wire signals only the core ASC.
        fixture = Path(__file__).resolve().parents[1]/"tests/wedeo-oracle/data/aac_hev2.m4a"
        run(*ff, "-i", fixture, "-c:a", "copy", "-smc-interval", "1", "-f", "latm", out)
        wire_he = out.read_bytes()
        assert run(*wd, "-f", "loas", "-i", "pipe:0", "-c:a", "copy", "-f", "latm", "-", data=wire_he) == wire_he
        for size in (8153, 8154):
            padded = padded_adts(adts.read_bytes(), size)
            results = [subprocess.run([*tool, "-f", "aac", "-i", "pipe:0", "-c:a", "copy", "-f", "latm", "-"],
                                      input=padded, capture_output=True, timeout=15) for tool in (ff, wd)]
            assert [p.returncode == 0 for p in results] == [size == 8153]*2
            assert results[0].stdout == results[1].stdout
            if size == 8153:
                assert len(results[0].stdout) == 8191+3
        wire = ref.read_bytes()
        source(wav, 16, 4, 3097, 16000)
        run(*ff, "-i", wav, "-c:a", "aac", "-f", "latm", out)
        for damaged in (wire[:-1], wire + out.read_bytes(), frame("1"+"0"*15),frame("001000001"+"0"*32)):
            p = subprocess.run([args.wedeo, "inspect", "--decoded-proof", "--json", "pipe:0"], input=damaged,
                               capture_output=True, timeout=15)
            assert p.returncode and not p.stdout, p.stdout[:160]
        for value in ("0","65536"):
            p = subprocess.run([*wd, "-i", wav, "-smc-interval", value, out], capture_output=True, timeout=15)
            assert p.returncode and b"smc-interval" in p.stderr
        print("LATM version 1 fixed-size packets, ancillary bits, raw copy, invalid interval and truncated input controls passed")


if __name__ == "__main__":
    main()
