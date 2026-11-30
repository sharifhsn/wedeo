#!/usr/bin/env python3
"""Independently compare MXF picture descriptors with coded fields and original media."""
import argparse
import json
import struct
import tempfile
from pathlib import Path
from check_mxf_encode import ber, packet_bytes, probe, raw, run, sha, subdescriptor


def local_sets(data, kind):
    at=0;sets=[]
    while at<len(data):
        key=data[at:at+16];size,pos=ber(data,at+16);end=pos+size
        assert end<=len(data)
        if key[:14]==bytes.fromhex('060e2b34025301010d0101010101') and key[14]==kind:
            fields={}
            while pos<end:
                tag,n=struct.unpack_from('>HH',data,pos);pos+=4;fields[tag]=data[pos:pos+n];pos+=n
            assert pos==end
            sets.append(fields)
        at=end
    return sets


def main():
    p=argparse.ArgumentParser()
    for k in ('wedeo','oracle','generator','prores','cinema','fixtures','receipt'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();ff=a.oracle;profiles=[];colors=[];dci=[];boxed=[]
    with tempfile.TemporaryDirectory() as path:
        tmp=Path(path)
        for i in range(6):
            for field in ('p','tff','bff'):
                src=a.prores/f'prores-{i}-{field}.mov';ref=probe(ff,src)
                for mode in ('mxf','mxf_opatom'):
                    out=tmp/'prores.mxf'
                    run([a.wedeo,'ffmpeg','-y','-i',src,'-map','0:v','-c','copy','-f',mode,out])
                    info=probe(ff,out);refst=ref['streams'][0];st=info['streams'][0]
                    assert st['width']==refst['width'] and st['height']==refst['height'] and st['pix_fmt']==refst['pix_fmt']
                    assert [p['data_hash'] for p in info['packets']]==[p['data_hash'] for p in ref['packets']]
                    if field=='p': assert st.get('field_order')=='progressive'
                    native=raw(ff,out,st,0);assert native==raw(ff,src,refst,0)
                    frame_data=json_key_frames(ff,out)
                    assert frame_data==json_key_frames(ff,src),(i,field,frame_data)
                    coded=packet_bytes(out.read_bytes(),info['packets'][0])
                    dominance=(coded[20]>>2)&3
                    assert dominance=={'p':0,'tff':1,'bff':2}[field]
                    desc=local_sets(out.read_bytes(),0x28);assert len(desc)==2
                    for s in desc:
                        assert s[0x320c]==bytes([int(field!='p')])
                        assert int.from_bytes(s[0x3202],'big')==st['height']>>(field!='p')
                        assert int.from_bytes(s.get(0x3212,b'\0'),'big')==dominance
                        assert s[0x3201][14]==i+1
                    profiles.append(dict(profile=i,field=field,mode=mode,field_dominance=dominance,frames=len(frame_data),checksum=sha(native)))
        base=a.fixtures/'grid/pal-mxf.mxf'
        for name,primary,trc,matrix,rng in [('pq','bt2020','smpte2084','bt2020nc','pc'),
                                            ('hlg','bt2020','arib-std-b67','bt2020nc','tv'),
                                            ('709','bt709','bt709','bt709','tv'),('pal','bt470bg','5','bt470bg','tv')]:
            src=tmp/'tagged.mxf';out=tmp/'tags-out.mxf'
            run([a.generator,'-v','error','-y','-i',base,'-map','0:v','-vf',f'setparams=color_primaries={primary}:color_trc={trc}:colorspace={matrix}:range={rng}', '-c:v','jpeg2000','-threads','1','-pred','1','-format','j2k',
                 '-color_primaries',primary,'-color_trc',trc,'-colorspace',matrix,'-color_range',rng,src])
            run([a.wedeo,'ffmpeg','-y','-i',src,'-c','copy',out])
            source=probe(ff,src)['streams'][0];target=probe(ff,out)['streams'][0]
            tags=('color_primaries','color_transfer','color_space','color_range')
            assert all(source.get(k)==target.get(k) for k in tags) and all(k in target for k in tags),(name,source,target)
            assert raw(ff,out,target,0)==raw(ff,src,source,0)
            colors.append(dict(case=name,emitted={k:target[k] for k in tags}))
        for mode in ('mxf','mxf_opatom'):
            original=probe(ff,a.cinema)
            assert original['streams'][0]['pix_fmt']=='xyz12le'
            checks={}
            for label,cli in [('wedeo',[a.wedeo,'ffmpeg']),('ffmpeg',[ff,'-v','error'])]:
                out=tmp/(label+'.mxf')
                run([*cli,'-y','-i',a.cinema,'-map','0:v','-c','copy','-f',mode,out])
                obj=probe(ff,out);wire=out.read_bytes();packet=packet_bytes(wire,obj['packets'][0])
                coded=int.from_bytes(packet[6:8],'big')
                desc=local_sets(wire,0x5a);actual={int.from_bytes(s[0x8401],'big') for s in desc}
                assert len(actual)==1 and coded==3 and raw(ff,out,obj['streams'][0],0)==raw(ff,a.cinema,original['streams'][0],0)
                if label=='wedeo':assert actual=={coded} and subdescriptor(wire,packet)
                checks[label]=dict(coded_rsiz=coded,descriptor_rsiz=actual.pop(),packet_sha256=sha(packet))
            assert checks['wedeo']['packet_sha256']==checks['ffmpeg']['packet_sha256']
            dci.append(dict(mode=mode,checks=checks))
        src=tmp/'boxed.mov'
        run([a.generator,'-v','error','-y','-i',base,'-map','0:v','-vf',f'setparams=color_primaries={primary}:color_trc={trc}:colorspace={matrix}:range={rng}', '-c:v','jpeg2000','-pred','1','-threads','1','-format','jp2','-write_tmcd','0',src])
        original=probe(ff,src);body=src.read_bytes()
        for mode in ('mxf','mxf_opatom'):
            out=tmp/'unboxed.mxf'
            run([a.wedeo,'ffmpeg','-y','-i',src,'-c','copy','-f',mode,out])
            info=probe(ff,out);assert len(info['packets'])==len(original['packets'])
            for r,s in zip(original['packets'],info['packets']):
                b=packet_bytes(body,r);c=packet_bytes(out.read_bytes(),s)
                at=0
                while b[at+4:at+8]!=b'jp2c':at+=struct.unpack_from('>I',b,at)[0]
                assert b[at+8:at+struct.unpack_from('>I',b,at)[0]]==c
            assert raw(ff,out,info['streams'][0],0)==raw(ff,src,original['streams'][0],0)
            boxed.append(dict(mode=mode,frames=len(info['packets'])))
    a.receipt.write_text(json.dumps(dict(binary_sha256=sha(a.wedeo.read_bytes()),oracle_sha256=sha(ff.read_bytes()),profiles=profiles,colors=colors,digital_cinema=dci,unboxed=boxed),indent=2)+'\n')
    print(len(profiles),'ProRes profile/field copies,',len(colors),'colour combinations,',len(dci),'cinema profiles and',len(boxed),'boxed inputs')


def json_key_frames(ff,path):
    return json.loads(run([ff.with_name('ffprobe'),'-v','error','-select_streams','v','-show_frames','-show_entries','frame=interlaced_frame,top_field_first,pict_type','-of','json',path]))['frames']


if __name__=='__main__':main()
