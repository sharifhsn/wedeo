"""Compare chained Ogg playback and packet copy with independently decoded links."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from check_ac3 import run, sample_array
from check_alac import source
from check_ogg_flac import checksum, page_offsets


def split_links(data):
    starts = []
    serials = set()
    ended = True
    for off, _, end in page_offsets(data):
        flags = data[off+5]
        serial = data[off+14:off+18]
        if ended:
            assert flags & 2 and serial not in serials
            starts.append(off)
            serials.add(serial)
        else:
            assert not flags & 2 and serial == current
        current = serial
        ended = bool(flags & 4)
    assert ended
    return [data[a:b] for a, b in zip(starts, starts[1:] + [len(data)])]


def headers_only(link):
    pages = list(page_offsets(link))
    # These encoder fixtures put all comments/setup on their second page.
    prefix = link[:pages[1][2]]
    eos = bytearray(27)
    eos[:6] = b"OggS\x00\x04"
    eos[14:18] = link[14:18]
    eos[18:22] = (2).to_bytes(4, "little")
    eos[22:26] = checksum(eos).to_bytes(4, "little")
    return prefix + eos


def contents(link):
    """Recover comments and coded packets, including streams FFprobe cannot open by themselves."""
    packets = []
    partial = bytearray()
    for off, body, end in page_offsets(link):
        pos = body
        for length in link[off+27:body]:
            partial.extend(link[pos:pos+length])
            pos += length
            if length < 255:
                packets.append(bytes(partial))
                partial.clear()
        assert pos == end
    assert not partial
    if packets[0].startswith(b"OpusHead"):
        comments, audio = packets[1][8:], packets[2:]
    elif packets[0].startswith(b"\x01vorbis"):
        comments, audio = packets[1][7:], packets[3:]
    else:
        assert packets[0].startswith(b"\x7fFLAC")
        count = int.from_bytes(packets[0][7:9], "big")
        comments = next(p[4:] for p in packets[1:1+count] if p[0] & 127 == 4)
        audio = packets[1+count:]
    pos = 4 + int.from_bytes(comments[:4], "little")
    count = int.from_bytes(comments[pos:pos+4], "little")
    pos += 4
    tags = {}
    for _ in range(count):
        length = int.from_bytes(comments[pos:pos+4], "little")
        key, value = comments[pos+4:pos+4+length].decode().split("=", 1)
        tags[key.lower()] = value
        pos += 4 + length
    if not audio:
        for off, _, end in page_offsets(link):
            page = bytearray(link[off:end])
            expected = int.from_bytes(page[22:26], "little")
            page[22:26] = bytes(4)
            assert checksum(page) == expected
        assert page[5] & 4 and page[26] == 0
    return tags, audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wedeo", required=True, type=Path)
    parser.add_argument("--oracle", type=Path, default=Path("target/ffmpeg-oracle/ffmpeg"))
    parser.add_argument("--libopus-reference", default="ffmpeg",
                        help="FFmpeg installation with the libopus decoder for the independent PCM check")
    args = parser.parse_args()
    wd = [args.wedeo, "ffmpeg", "-y"]
    ff = [args.oracle, "-v", "error", "-y"]
    probe = args.oracle.with_name("ffprobe")

    def decode(tool, audio, fmt):
        return run(*tool, "-i", "pipe:0", "-f", fmt, "-", data=audio)

    def packets(audio):
        doc = json.loads(run(probe, "-v", "error", "-show_packets", "-show_data_hash", "sha256",
                             "-of", "json", "pipe:0", data=audio))
        return [p["data_hash"] for p in doc["packets"]]

    def tags(link):
        stream = json.loads(run(probe, "-v", "error", "-show_streams", "-of", "json",
                                "pipe:0", data=link))["streams"][0]
        return stream.get("tags", {})

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        wav, out, chain = [root / name for name in ("source.wav", "copy.ogg", "chain.ogg")]
        for codec, mask, bits in [("flac", 3, 24), ("libopus", 3, 16), ("libvorbis", 3, 16)]:
            fmt = "s32le" if codec == "flac" else "s16le"
            links = []
            for i, count in enumerate([16037, 81019, 2073]):
                source(wav, bits, mask, count, 16000)
                options = {"flac": ["-frame_size", str([1024, 2048, 512][i])],
                           "libopus": ["-b:a", str([32000, 64000, 48000][i])],
                           "libvorbis": ["-q:a", str([2, 5, 3][i])]}[codec]
                run(*ff, "-i", wav, "-c:a", codec, *options, "-metadata", f"title=part{i}", out)
                links.append(out.read_bytes())
            whole = b"".join(links)
            chain.write_bytes(whole)
            # Starting in a replacement link must use its own codec setup.
            selected = root / "selected.ogg"
            selected.write_bytes(links[1])
            take = ["-t", "0.15", "-c:a", "copy", "-f", "mp4"]
            gold = root / "reference.mp4"
            cut = root / "selected.mp4"
            run(*ff, "-ss", "0.025", "-i", selected, *take, gold)
            expected = run(*ff, "-threads", "1", "-i", gold, "-f", fmt, "-")
            assert expected
            for path in (chain, "pipe:0"):
                run(*wd, "-ss", str(16037/16000 + 0.025), "-i", path, *take, cut,
                    data=whole if path == "pipe:0" else None)
                assert run(*ff, "-threads", "1", "-i", cut, "-f", fmt, "-") == expected
            geometry = ["-show_entries", "stream=start_pts,duration_ts,time_base:format=duration", "-of", "json"]
            for opts in (geometry, ["-show_packets", "-show_data_hash", "sha256", "-of", "json"]):
                native = json.loads(run(args.wedeo, "ffprobe", *opts, chain))
                oracle = json.loads(run(probe, "-v", "error", *opts, chain))
                if native != oracle and "packets" in oracle:
                    mismatch = next(((x, y) for x, y in zip(native["packets"], oracle["packets"]) if x != y), None)
                    raise AssertionError((codec, len(native["packets"]), len(oracle["packets"]), mismatch))
                assert native == oracle, (codec, native, oracle)
            reference = b"".join(decode(ff, link, fmt) for link in links)
            expected = b"".join(decode(wd, link, fmt) for link in links)
            assert len(reference) == len(expected), (codec, len(reference), len(expected))
            if codec == "flac":
                assert expected == reference
            elif codec == "libvorbis":
                differences = (abs(a-b) for a, b in zip(sample_array("h", reference), sample_array("h", expected)))
                assert max(differences) <= 1, codec
            # Record independent decoder differences separately from the join invariant.
            # Opus SILK decoding differs between FFmpeg's native decoder and opus1.
            if codec == "libopus":
                a, b = sample_array("h", reference), sample_array("h", expected)
                public_api = [args.libopus_reference, "-v", "error", "-c:a", "libopus", "-request_sample_fmt", "flt"]
                libopus = sample_array("h", b"".join(decode(public_api, link, fmt) for link in links))
                native_pcm = bytearray()
                for link in links:
                    selected.write_bytes(link)
                    typed = root / "native.wav"
                    run(args.wedeo, "transcode", "-y", "-i", selected, "-o", typed,
                        "--no-video", "--audio", "pcm_s16le")
                    start = len(native_pcm) // 2
                    native_pcm.extend(run(*ff, "-i", typed, "-f", fmt, "-"))
                    stop = len(native_pcm) // 2
                    audio = contents(link)[1]
                    if audio and all(packet[0] >> 3 >= 16 for packet in audio):
                        assert max(abs(x-y) for x,y in zip(a[start:stop], b[start:stop])) <= 1
                native = sample_array("h", native_pcm)
                assert len(libopus) == len(native) == len(a) == len(b)
                compatibility_peak = max(abs(x-y) for x,y in zip(a,b))
                native_peak = max(abs(x-y) for x,y in zip(libopus,native))
                print("Opus signed-16 peaks against FFmpeg and libopus", compatibility_peak, native_peak)
                assert native_peak <= 2, native_peak
            empty = [headers_only(link) for link in links]
            decoded = [decode(wd, link, fmt) for link in links]
            for order in ((1, 0, 2), (0, 1, 2), (0, 2, 1)):
                pieces = [empty[i] if i == 1 else links[i] for i in order]
                expected_short = b"".join(decoded[i] for i in order if i != 1)
                assert decode(wd, b"".join(pieces), fmt) == expected_short
            for pieces in ([links[0], empty[1], links[2]], [links[0], empty[1], empty[2]],
                           [empty[0], empty[1], links[2]], empty):
                wire = b"".join(pieces)
                out.write_bytes(wire)
                records = list(map(contents, pieces))
                expected_short = b"".join(pcm for pcm, (_, audio) in zip(decoded, records) if audio)
                assert run(*wd, "-i", out, "-f", fmt, "-") == expected_short
                for pipe in (False, True):
                    copy = root / "empty-copy.ogg"
                    options = ["-i", "pipe:0" if pipe else out, "-c:a", "copy", "-metadata:s:a",
                               "language=fra", "-f", "ogg", "pipe:1" if pipe else copy]
                    result = run(*wd, *options, data=wire if pipe else None)
                    data = result if pipe else copy.read_bytes()
                    copied = list(map(contents, split_links(data)))
                    assert copied == [(dict(tags, language="fra"), audio) for tags, audio in records], codec
                    assert decode(wd, data, fmt) == expected_short
            payloads = [packets(link) for link in links]
            for pipe in (False, True):
                input_args = ["-i", "pipe:0" if pipe else chain]
                data = whole if pipe else None
                pcm = run(*wd, *input_args, "-f", fmt, "-", data=data)
                assert pcm == expected, (codec, pipe, len(pcm), len(expected))
                result = run(*wd, *input_args, "-c:a", "copy", "-f", "ogg",
                             "pipe:1" if pipe else out, data=data)
                copied = split_links(result if pipe else out.read_bytes())
                assert len(copied) == len(links)
                titles = [tags(link).get("title") for link in copied]
                assert titles == [f"part{i}" for i in range(len(links))], (codec, pipe, titles)
                assert [packets(link) for link in copied] == payloads
                assert b"".join(decode(ff, link, fmt) for link in copied) == reference
                if codec == "flac":
                    report = json.loads(run(args.wedeo, "inspect", "--decoded-proof", "--json",
                                            input_args[-1], data=data))
                    track = report["decoded_tracks"][0]
                    assert track["audio_sample_frames"] == len(expected)//8
                    assert track["pcm_sha256"] == hashlib.sha256(expected).hexdigest()
                    assert track["verified_flac_frame_crcs"] == sum(map(len, payloads))
            run(*wd, "-i", chain, "-c:a", "copy", "-metadata:s:a", "language=fra",
                "-metadata:s:a:0", "title=", out)
            for link in split_links(out.read_bytes()):
                labels = tags(link)
                assert labels.get("language") == "fra" and "title" not in labels, (codec, labels)
            # Container copies that cannot carry the link-specific headers must signal failure.
            dst = root / "copy.mka"
            result = subprocess.run([*wd, "-i", chain, "-c:a", "copy", dst], capture_output=True, timeout=20)
            assert result.returncode and b"Ogg link boundaries" in result.stderr
            result = subprocess.run([*wd, "-i", chain, "-ss", "1.7", "-t", "0.25",
                                     "-c:a", "copy", out], capture_output=True, timeout=20)
            assert result.returncode and b"replacement Ogg link" in result.stderr
            run(*wd, "-i", chain, "-c:a", "pcm_" + fmt, dst)
            assert decode(wd, dst.read_bytes(), fmt) == expected, codec
            if codec == "flac":
                # Change just a frame footer in the second link and repair the outer page CRC.
                damaged = bytearray(links[1])
                begin, _, end = list(page_offsets(damaged))[-1]
                damaged[end-1] ^= 1
                damaged[begin+22:begin+26] = bytes(4)
                damaged[begin+22:begin+26] = checksum(damaged[begin:end]).to_bytes(4, "little")
                result = subprocess.run([args.wedeo, "inspect", "--verify", "--json", "pipe:0"],
                                        input=links[0]+damaged+links[2], capture_output=True, timeout=20)
                assert result.returncode and b"crc" in result.stderr.lower(), result.stderr
            print(f"{codec}: three links, file/pipe playback, independently decoded packet copies and container controls passed")


if __name__ == "__main__":
    main()
