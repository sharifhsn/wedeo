#!/usr/bin/env python3
"""Exercise Wedeo AVI output with the pinned FFmpeg writer and independent reader."""
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path


def run(args, data=None):
    p = subprocess.run(args, input=data, capture_output=True, timeout=90)
    if p.returncode:
        raise RuntimeError(f"{args}: {p.stderr.decode(errors='replace')[-450:]}")
    return p.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def packet_report(probe, path, track):
    return json.loads(run([probe, '-v', 'error', '-select_streams', track, '-show_packets',
                           '-show_data_hash', 'sha256', '-show_entries',
                           'packet=pts,dts,duration,flags,size,data_hash:stream=codec_name,time_base,start_pts,duration_ts,width,height,pix_fmt,sample_aspect_ratio,channels,sample_rate',
                           '-of', 'json', path]))


def decode(ff, path, stream, seek=None, pixel=None):
    args = [ff, '-v', 'error', '-threads', '1']
    if seek:
        args += ['-ss', seek]
    args += ['-i', path, '-map', '0:' + stream]
    if stream == 'a':
        if seek:
            args += ['-t', '0.09375']
        args += ['-f', 's16le']
    else:
        if seek:
            args += ['-frames:v', '2']
        if pixel:
            args += ['-pix_fmt', pixel]
        args += ['-fps_mode', 'passthrough', '-f', 'rawvideo']
    return run(args + ['pipe:1'])


def indices(wire):
    chunks = {}
    def walk(begin, end):
        pos = begin
        while pos < end:
            tag, size = struct.unpack_from('<4sI', wire, pos)
            stop = pos + 8 + size
            assert stop <= end
            if tag in (b'RIFF', b'LIST'):
                name = wire[pos + 8:pos + 12]
                chunks[name] = chunks.get(name, 0) + 1
                walk(pos + 12, stop)
            else:
                chunks[tag] = chunks.get(tag, 0) + 1
            pos = stop + (size & 1)
        assert pos == end
    walk(0, len(wire))
    return {k.decode(): chunks.get(k, 0) for k in (b'AVI ', b'AVIX', b'idx1', b'indx', b'ix00', b'ix01')}


def main():
    parser = argparse.ArgumentParser()
    for name in ('wedeo', 'oracle', 'fixtures', 'receipt'):
        parser.add_argument('--' + name, type=Path, required=True)
    a = parser.parse_args()
    ff, fp = a.oracle, a.oracle.with_name('ffprobe')
    rows, encodes, negatives = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        out, stock = (Path(tmp) / name for name in ('out.avi', 'stock.avi'))
        for name in ('part2-p', 'part2-b', 'ffv1-pcm', 'dib-pcm', 'dib-flipped', 'continued'):
            src = a.fixtures / (name + '.avi')
            maps = ['-map', '0:v', '-map', '0:a', '-c', 'copy']
            run([ff, '-v', 'error', '-y', '-i', src, *maps, stock])
            reference = {t: packet_report(fp, stock, t) for t in ('v', 'a')}
            for pipe, split in ((False, False), (True, False), (False, True), (True, True)):
                dest = 'pipe:1' if pipe else out
                source = 'pipe:0' if pipe else src
                opts = ['-avi_segment_size', '16384'] if split else []
                cmd = [a.wedeo, 'ffmpeg', '-y', '-i', source, *maps, *opts, '-f', 'avi', dest]
                result = run(cmd, src.read_bytes() if pipe else None)
                if pipe:
                    out.write_bytes(result)
                wire = out.read_bytes()
                idx = indices(wire)
                assert idx['AVI '] == idx['idx1'] == 1 and (idx['AVIX'] > 0) == split, (name, idx)
                if split:
                    assert idx['indx'] == 2 and idx['ix00'] and idx['ix01']
                streams = {}
                for t in ('v', 'a'):
                    actual = packet_report(fp, out, t)
                    assert actual == reference[t], (name, pipe, split, t, actual['streams'], reference[t]['streams'])
                    full = decode(ff, out, t)
                    assert full and full == decode(ff, src, t)
                    seeks = {}
                    for point in ('0.25', '0.67'):
                        window = decode(ff, out, t, point)
                        assert window and window == decode(ff, stock, t, point)
                        seeks[point] = sha(window)
                    streams[t] = dict(packets=len(actual['packets']), stream=actual['streams'][0],
                                      decoded_bytes=len(full), decoded_sha256=sha(full), seeks=seeks,
                                      packet_report_sha256=sha(json.dumps(actual, sort_keys=True).encode()))
                rows.append(dict(input=name, input_sha256=sha(src.read_bytes()), pipe=pipe,
                                 segmented=split, indices=idx, output_sha256=sha(wire), streams=streams))
        src = a.fixtures / 'part2-p.avi'
        run([a.wedeo, 'ffmpeg', '-y', '-i', src, '-map', '0:v', '-map', '0:a',
             '-c:v', 'ffv1', '-c:a', 'pcm_s16le', out])
        for t in ('v', 'a'):
            raw = decode(ff, out, t)
            assert raw and raw == decode(ff, src, t)
            encodes.append(dict(codec='ffv1' if t == 'v' else 'pcm_s16le', decoded_sha256=sha(raw)))
        width, height, frames = 11, 7, 4
        rgb = bytes((i * 31 + i // 11) % 256 for i in range(width * height * 3 * frames))
        run([a.wedeo, 'ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '11x7',
             '-framerate', '24000/1001', '-i', 'pipe:0', '-c:v', 'rawvideo', out], rgb)
        assert decode(ff, out, 'v', pixel='bgr24') == rgb
        report = packet_report(fp, out, 'v')
        assert report['streams'][0]['time_base'] == '1001/24000'
        assert [int(p['size']) for p in report['packets']] == [36 * height] * frames
        encodes.append(dict(codec='rawvideo', decoded_sha256=sha(rgb), packets=len(report['packets'])))
        for opts, message in ((['-c', 'copy', '-avi_segment_size', '10'], b'segment size'),
                              (['-c', 'copy', '-avi_segment_size', 'x'], b'segment size'),
                              (['-map', '0:a', '-c:a', 'pcm_s16be'], b'unsupported AVI audio codec')):
            p = subprocess.run([a.wedeo, 'ffmpeg', '-i', src, *opts, '-f', 'avi', 'pipe:1'],
                               capture_output=True, timeout=30)
            assert p.returncode and not p.stdout and message in p.stderr, (opts, p.stderr)
            negatives.append(dict(options=opts, stderr=p.stderr.decode().strip()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),
                                         oracle_sha256=sha(ff.read_bytes()), cases=rows,
                                         encodes=encodes, rejected=negatives), indent=2) + '\n')
    print(f'{len(rows)} paired AVI copies, {len(encodes)} fresh stream readbacks, {len(negatives)} refusals')


if __name__ == '__main__':
    main()
