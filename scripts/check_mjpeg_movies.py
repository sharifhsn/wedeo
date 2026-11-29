#!/usr/bin/env python3
"""Compare native MJPEG planes, coded sampling and movie clocks with FFmpeg."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


def run(args, data=None):
    p = subprocess.run(args, input=data, capture_output=True, timeout=90)
    if p.returncode:
        raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-450:]}')
    return p.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def planes(native, reference, width, height, sampling, count):
    chroma_width = width if sampling == '444' else (width + 1) // 2
    chroma_height = (height + 1) // 2 if sampling == '420' else height
    sizes = [width * height, chroma_width * chroma_height, chroma_width * chroma_height]
    frame_size = sum(sizes)
    assert len(native) == len(reference) == frame_size * count
    result = []
    offset = 0
    for size in sizes:
        a, b = (b''.join(buf[start:start + size] for start in range(offset, len(buf), frame_size))
                for buf in (native, reference))
        diff = [abs(x-y) for x, y in zip(a, b)]
        peak, outliers = max(diff), sum(x > 1 for x in diff)
        assert peak <= 3 and 100 * outliers < len(diff)
        result.append(dict(samples=len(diff), peak=peak, beyond_one=outliers,
                           native_sha256=sha(a), reference_sha256=sha(b)))
        offset += size
    return result


def clocks(probe, path):
    r = json.loads(run([probe, '-v', 'error', '-show_entries', 'frame=pts,duration:stream=time_base',
                        '-of', 'json', path]))
    tb = Fraction(r['streams'][0]['time_base'])
    return [[tb * f['pts'], tb * f['duration']] for f in r['frames']]


def main():
    p = argparse.ArgumentParser()
    for key in ('wedeo', 'oracle', 'generator', 'fixtures', 'receipt'):
        p.add_argument('--' + key, required=True, type=Path)
    a = p.parse_args()
    a.fixtures.mkdir(exist_ok=True, parents=True)
    ff, fp = a.oracle, a.oracle.with_name('ffprobe')
    inputs = []
    for wh in ('65x47', '96x64'):
        for sampling in ('420', '422', '444'):
            f = a.fixtures / f'{sampling}-{wh}.avi'
            run([a.generator, '-v', 'error', '-y', '-f', 'lavfi', '-i',
                 f'testsrc=size={wh}:rate=24000/1001', '-frames:v', '9', '-threads', '1',
                 '-c:v', 'mjpeg', '-q:v', '3', '-pix_fmt', f'yuvj{sampling}p', f])
            inputs.append((f, sampling, 'full'))
            for ext in ('mov', 'mkv'):
                out = f.with_suffix('.' + ext)
                run([ff, '-v', 'error', '-y', '-i', f, '-map', '0:v', '-c', 'copy',
                     *(['-movflags', 'faststart'] if ext == 'mov' else []), out])
                inputs.append((out, sampling, 'full'))
    rows, refused = [], []
    raw = ['-map', '0:v:0', '-c:v', 'rawvideo', '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1']
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        src = (a.fixtures / '422-65x47.avi').read_bytes()
        # Replace only the COM segment text; keep all AVI chunk and index sizes valid.
        note = src.index(b'\xff\xfe')
        before = src[note+4:note+2+int.from_bytes(src[note+2:note+4], 'big')]
        assert before.startswith(b'Lavc') and len(before) >= 9
        limited = path / 'limited.avi'
        limited.write_bytes(src.replace(before, b'CS=ITU601'.ljust(len(before), b'\0')))
        inputs.append((limited, '422', 'limited'))
        for file, sampling, nominal in inputs:
            wire = file.read_bytes()
            opts = ['-show_packets', '-show_data_hash', 'sha256', '-show_entries',
                    'packet=pts,dts,duration,data_hash', '-of', 'json']
            packets = json.loads(run([fp, '-v', 'error', *opts, file]))['packets']
            ref = run([ff, '-v', 'error', '-i', file, *raw])
            times = clocks(fp, file)
            for pipe in (False, True):
                source, data = ('pipe:0', wire) if pipe else (file, None)
                proof = json.loads(run([a.wedeo, 'inspect', '--verify', '--picture-hash', '--json', source], data))
                track = proof['tracks'][0]
                assert proof['verified'] and proof['decoded_units'] == len(packets) == 9
                assert (track['pixel_layout'], track['color_range']) == (f'yuv{sampling}p', nominal)
                assert json.loads(run([a.wedeo, 'ffprobe', *opts, source], data))['packets'] == packets
                pixels = run([a.wedeo, 'ffmpeg', '-i', source, *raw], data)
                stats = planes(pixels, ref, track['width'], track['height'], sampling, len(packets))
                archive = path / 'out.mkv'
                run([a.wedeo, 'ffmpeg', '-y', '-i', source, '-map', '0:v', '-c:v', 'ffv1',
                     '-fps_mode', 'passthrough', archive], data)
                assert run([ff, '-v', 'error', '-i', archive, *raw]) == pixels
                actual = clocks(fp, archive)
                assert len(times) == len(actual) and all(abs(x-y) <= Fraction(1,1000)
                    for xrow, yrow in zip(times, actual) for x,y in zip(xrow,yrow))
                rows.append(dict(input=file.name, input_sha256=sha(wire), pipe=pipe, sampling=sampling,
                                 range=nominal, pictures=len(times), planes=stats, archive_sha256=sha(pixels),
                                 source_clocks=[[str(x) for x in row] for row in times],
                                 archive_clocks=[[str(x) for x in row] for row in actual]))
        original = a.fixtures / '420-96x64.avi'
        packet = json.loads(run([fp, '-v', 'error', '-show_packets', '-show_entries', 'packet=pos,size',
                                 '-of', 'json', original]))['packets'][-1]
        base, size = int(packet['pos']), int(packet['size'])
        for label, offset in [('bad-soi',base), ('bad-eoi',base+size-2)]:
            data = bytearray(original.read_bytes())
            assert data[offset] == 255
            data[offset] = 0
            for pipe in (False, True):
                bad = path / 'bad.avi'
                bad.write_bytes(data)
                result = subprocess.run([a.wedeo, 'inspect', '--verify','--picture-hash','--json',
                                         'pipe:0' if pipe else bad],input=data if pipe else None,capture_output=True,timeout=30)
                assert result.returncode and not result.stdout and b'[mjpeg]' in result.stderr
                assert (b'SOI' if label == 'bad-soi' else b'EOI') in result.stderr
                refused.append(dict(case=label, pipe=pipe, sha256=sha(data), error=result.stderr.decode().strip()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()), oracle_sha256=sha(ff.read_bytes()),
                                         cases=rows, refused=refused), indent=2) + '\n')
    print(f'{len(rows)} decoded and independently archived movie paths, {len(refused)} damaged-input refusals')


if __name__ == '__main__':
    main()
