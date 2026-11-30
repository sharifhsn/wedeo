#!/usr/bin/env python3
"""Verify Wedeo OP1a/OP-Atom outputs through immutable independent FFmpeg binaries."""
import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(args, data=None):
    p = subprocess.run(args, input=data, capture_output=True, timeout=90)
    if p.returncode:
        raise RuntimeError(f'{args}: {p.stderr.decode(errors="replace")[-400:]}')
    return p.stdout


def probe(ff, f):
    return json.loads(run([ff.with_name('ffprobe'), '-v', 'error', '-show_packets',
                           '-show_data_hash', 'sha256', '-show_entries',
                           'packet=stream_index,pts,dts,duration,size,flags,pos,data_hash:'
                           'stream=codec_name,pix_fmt,time_base,width,height,channels,sample_rate,color_range,color_space,color_transfer,color_primaries,field_order,duration_ts:format_tags=timecode',
                           '-of', 'json', f]))


def raw(ff, f, st, index, seek=None):
    args = [ff, '-v', 'error', '-threads', '1']
    if seek: args += ['-ss', seek]
    args += ['-i', f, '-map', f'0:{index}']
    if 'channels' in st:
        if seek: args += ['-t', '0.071']
        args += ['-f', st['codec_name'].removeprefix('pcm_')]
    else:
        if seek: args += ['-frames:v', '2']
        args += ['-pix_fmt', st['pix_fmt'], '-fps_mode', 'passthrough', '-f', 'rawvideo']
    return run(args + ['pipe:1'])


def ber(wire, at):
    n = wire[at]
    if n < 128: return n, at + 1
    size = n & 127
    assert 1 <= size <= 8
    return int.from_bytes(wire[at+1:at+1+size], 'big'), at+1+size


def subdescriptor(wire, packet):
    """Match the referenced MXF subdescriptor to the first actual coded SIZ."""
    uid_tag, sub_uid, sets, primed = [], [], [], set()
    at = 0
    while at < len(wire):
        key = wire[at:at+16]
        assert key[:4] == bytes.fromhex('060e2b34')
        size, pos = ber(wire, at+16)
        end = pos + size
        assert end <= len(wire)
        if key == bytes.fromhex('060e2b34020501010d01020101050100'):
            count, unit = struct.unpack_from('>II', wire, pos)
            assert unit == 18
            for i in range(count):
                p = pos+8+unit*i
                primed.add(int.from_bytes(wire[p:p+2],'big'))
        if key.startswith(bytes.fromhex('060e2b34025301010d0101010101')) and key[14] in (0x28,0x29,0x5a):
            props = {}; p = pos
            while p < end:
                tag, n = struct.unpack_from('>HH', wire, p); p+=4
                props[tag]=wire[p:p+n];p+=n
            assert p==end
            if key[14]==0x5a:
                sets.append(props);sub_uid.append(props[0x3c0a])
            elif 0x8100 in props: uid_tag.append(props[0x8100][8:])
        at=end
    assert len(sets)==2 and uid_tag==sub_uid and len(set(sub_uid))==1
    assert {0x8100,*range(0x8401,0x840c)}<=primed
    assert packet[:4]==b'\xffO\xffQ' and packet[-2:]==b'\xff\xd9'
    siz=packet[6:4+int.from_bytes(packet[4:6],'big')]
    for props in sets:
        cs=int.from_bytes(siz[34:36],'big')
        assert props[0x8401]==siz[:2]
        assert b''.join(props[tag] for tag in range(0x8402,0x840a))==siz[2:34]
        assert props[0x840a]==siz[34:36] and props[0x840b]==struct.pack('>II',cs,3)+siz[36:]
    return sha(siz)


def packet_bytes(wire,p):
    at=int(p['pos'])
    if wire[at:at+4]==bytes.fromhex('060e2b34'):
        _,at=ber(wire,at+16)
    data=wire[at:at+int(p['size'])]
    assert p['data_hash'].lower()=='sha256:'+sha(data)
    return data


def main():
    parser=argparse.ArgumentParser()
    for key in ('wedeo','oracle','fixtures','receipt'):parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args();ff=a.oracle;d=a.fixtures;wd=a.wedeo
    rows=[];fresh=[];negative=[]
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        plans=[(d/'grid'/(s+'-'+mode+'.mxf'),mode,[0,1] if mode=='mxf' else [0])
               for s in ('pal','ntsc','prores') for mode in ('mxf','mxf_opatom')]
        plans+=[(d/'split-sound.mxf','mxf',[0,2,1]),(d/'partial-pcm.mxf','mxf_opatom',[0]),(d/'fullword-pcm.mxf','mxf_opatom',[0])]
        for src,mode,mapping in plans:
            source=probe(ff,src); wire=src.read_bytes(); streams=source['streams']
            args=sum((['-map',f'0:{i}'] for i in mapping),[])
            stock=tmp/'stock.mxf'
            # The FFmpeg MXF writer accepts 16/24 bit. For an exact non-edit-sized
            # mono master use its reader as the oracle for source and native output.
            stock_ok='partial-pcm' not in src.name and 'fullword-pcm' not in src.name
            if stock_ok:
                run([ff,'-y','-v','error','-i',src,*args,'-c','copy','-f',mode,stock])
                stock_probe=probe(ff,stock)
            expected={i:raw(ff,src,streams[i],i) for i in mapping}
            for stdin,stdout in ((False,False),(True,False),(False,True),(True,True)):
                out=tmp/'wedeo.mxf'
                data=run([wd,'ffmpeg','-y','-i','pipe:0' if stdin else src,*args,'-c','copy','-f',mode,'pipe:1' if stdout else out],wire if stdin else None)
                if stdout:out.write_bytes(data)
                written=out.read_bytes(); info=probe(ff,out)
                assert len(info['streams'])==len(mapping)
                proof=json.loads(run([wd,'inspect','--verify','--picture-hash','--json',out]))
                assert proof['verified']
                tc=source.get('format',{}).get('tags',{}).get('timecode')
                got_tc=info['format']['tags']['timecode']
                assert got_tc==tc,(src,got_tc,tc)
                hashes=[];seek_hashes=[];size_marker=None;reports=[]
                for j,i in enumerate(mapping):
                    st=streams[i];got=info['streams'][j]
                    assert got==st,(src,got,st)
                    ref_packets=[p for p in source['packets'] if p['stream_index']==i]
                    actual=[p for p in info['packets'] if p['stream_index']==j]
                    keys=('pts','dts','duration','flags','size','data_hash')
                    strip=lambda seq:[[p.get(k) for k in keys] for p in seq]
                    assert strip(ref_packets)==strip(actual),(src,strip(ref_packets)[:2],strip(actual)[:2])
                    if stock_ok:
                        assert strip(actual)==strip([p for p in stock_probe['packets'] if p['stream_index']==j])
                    assert raw(ff,out,got,j)==expected[i]
                    for point in ('0.04','0.20'):
                        w=raw(ff,out,got,j,point)
                        assert w==raw(ff,src,st,i,point),(src,i,point)
                        seek_hashes.append(sha(w))
                    if st['codec_name']=='jpeg2000':size_marker=subdescriptor(written,packet_bytes(written,actual[0]))
                    hashes.append(sha(expected[i]));reports.append(sha(json.dumps(strip(actual)).encode()))
                rows.append(dict(source=src.name,mode=mode,stdin=stdin,stdout=stdout,timecode=got_tc,input_sha256=sha(wire),
                                 decoded_sha256=hashes,packet_report_sha256=reports,seek_sha256=seek_hashes,siz_sha256=size_marker))
        src=d/'grid/pal-mxf.mxf'
        ref=probe(ff,src);original=raw(ff,src,ref['streams'][0],0)
        for codec,opts in [('jpeg2000',['-pred','1']),('prores',['-profile:v','3'])]:
            out=tmp/'new.mxf'
            run([wd,'ffmpeg','-y','-i',src,'-map','0:v','-map','0:a','-c:v',codec,*opts,'-c:a','pcm_s16le','-timecode','10:11:12:13',out])
            obj=probe(ff,out);assert obj['format']['tags']['timecode']=='10:11:12:13'
            pixels=raw(ff,out,obj['streams'][0],0);assert len(pixels)==len(original)
            if codec=='jpeg2000':
                assert pixels==original
                subdescriptor(out.read_bytes(),packet_bytes(out.read_bytes(),obj['packets'][0]))
            else:
                mse=sum((x[0]-y[0])**2 for x,y in zip(struct.iter_unpack('<H',pixels),struct.iter_unpack('<H',original)))/(len(original)//2)
                assert mse<1023**2/1000
            assert raw(ff,out,obj['streams'][1],1)==raw(ff,src,ref['streams'][1],1)
            fresh.append(dict(codec=codec,picture_sha256=sha(pixels),timecode=obj['format']['tags']['timecode']))
        for opts in (['-map','0:v','-map','0:a','-c','copy','-f','mxf_opatom'],
                     ['-map','0:a','-c','copy','-f','mxf_opatom'],
                     ['-map','0:a','-c','copy','-f','mxf'],
                     ['-map','0:v','-c:v','ffv1','-f','mxf'],
                     ['-map','0:v','-c','copy','-timecode','25:00:00:00','-f','mxf']):
            p=subprocess.run([wd,'ffmpeg','-i',src,*opts,'pipe:1'],capture_output=True,timeout=60)
            assert p.returncode and not p.stdout and b'mxf' in p.stderr.lower(),(opts,p.stderr)
            negative.append(dict(options=opts,error=p.stderr.decode().strip()))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(wd.read_bytes()),oracle_sha256=sha(ff.read_bytes()),cases=rows,
                                         fresh=fresh,negative=negative),indent=2)+'\n')
    print(len(rows),'file/pipe copies,',len(fresh),'fresh A/V exports and',len(negative),'refusals')


if __name__=='__main__':main()
