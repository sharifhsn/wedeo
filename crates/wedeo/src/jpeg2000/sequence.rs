//! File and image-pipe JPEG 2000 framing. Tile lengths skip entropy data and
//! marker-segment lengths skip arbitrary COM bytes, as in jpeg2000_parser.c.
use super::invalid;
use std::io::{self, Read};
use wedeo_core::*;
use wedeo_syntax::jpeg2000::signal;

const MAX: usize = 256 * 1024 * 1024;
const CLOCK: Rational = Rational::new(1, 25);
fn ioerr(e: io::Error) -> Error {
    Error::io("j2k_pipe", &e)
}
pub(crate) struct SequenceFactory;
impl DemuxerFactory for SequenceFactory {
    fn descriptor(&self) -> &DemuxerDescriptor {
        &DemuxerDescriptor {
            name: "j2k_pipe",
            long_name: "JPEG 2000 image sequence",
            extensions: &["jp2", "j2k", "j2c", "jpc", "jph"],
            mime_types: &["image/jp2", "image/j2c", "image/jph"],
        }
    }
    fn probe(&self, b: &[u8], _: Option<&str>) -> u8 {
        if b.starts_with(openjp2::JP2_RFC3745_MAGIC) || b.starts_with(openjp2::J2K_CODESTREAM_MAGIC)
        {
            100
        } else {
            0
        }
    }
    fn open(&self, input: Box<dyn ByteSource>, _: ErrorPolicy) -> Result<Box<dyn Demuxer>> {
        open_sequence(input, CLOCK.invert())
    }
}
pub fn open_sequence(input: Box<dyn ByteSource>, fps: Rational) -> Result<Box<dyn Demuxer>> {
    if fps.num <= 0 || fps.den <= 0 {
        return Err(invalid("invalid image-sequence frame rate"));
    }
    let clock = fps.invert();
    let mut reader = BufByteSource::new(input);
    let bytes = picture(&mut reader)?.ok_or_else(|| invalid("empty image sequence"))?;
    let s = signal(&bytes)?;
    let mut v = VideoStreamParams::new(s.width, s.height, s.layout);
    v.avg_frame_rate = fps;
    let mut header = ContainerHeader::new("j2k_pipe");
    let mut t = TrackDescriptor::new(TrackId(0), CodecId::Jpeg2000, clock, StreamParams::Video(v));
    t.start_time = Timestamp::new(0);
    header.tracks.push(t);
    Ok(Box::new(Sequence {
        reader,
        clock,
        header,
        health: StreamHealth::new(),
        pending: Some(bytes),
        index: 0,
    }))
}
fn append(input: &mut BufByteSource, out: &mut Vec<u8>, n: usize) -> Result<()> {
    if n > MAX - out.len() {
        return Err(invalid("JPEG 2000 packet exceeds 256 MiB"));
    }
    if n <= 16 {
        let mut small = [0; 16];
        input.read_exact(&mut small[..n]).map_err(ioerr)?;
        out.extend_from_slice(&small[..n]);
        return Ok(());
    }
    let read = input.take(n as u64).read_to_end(out).map_err(ioerr)?;
    if read != n {
        return Err(invalid("truncated JPEG 2000 packet"));
    }
    Ok(())
}
fn boxed(input: &mut BufByteSource, out: &mut Vec<u8>) -> Result<()> {
    let mut coded = false;
    loop {
        if coded {
            let next = input.peek_prefix(12).map_err(ioerr)?;
            if next.is_empty()
                || next.starts_with(openjp2::JP2_RFC3745_MAGIC)
                || next.starts_with(openjp2::J2K_CODESTREAM_MAGIC)
            {
                return Ok(());
            }
        }
        let start = out.len();
        append(input, out, 8)?;
        let size = u32::from_be_bytes(out[start..start + 4].try_into().unwrap());
        let payload = match size {
            0 => {
                let cap = MAX - out.len();
                let n = input.take(cap as u64 + 1).read_to_end(out).map_err(ioerr)?;
                if n > cap {
                    return Err(invalid("JP2 box exceeds packet limit"));
                }
                if coded || &out[start + 4..start + 8] == b"jp2c" {
                    return Ok(());
                }
                return Err(invalid("missing JP2 codestream"));
            }
            1 => {
                append(input, out, 8)?;
                u64::from_be_bytes(out[start + 8..start + 16].try_into().unwrap()).checked_sub(16)
            }
            s => u64::from(s).checked_sub(8),
        }
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid("invalid JP2 box size"))?;
        if &out[start + 4..start + 8] == b"jp2c" {
            if coded {
                return Err(invalid("multiple codestreams inside one JP2 image"));
            }
            coded = true;
        }
        append(input, out, payload)?;
    }
}
fn raw(input: &mut BufByteSource, out: &mut Vec<u8>) -> Result<()> {
    append(input, out, 2)?;
    let mut open_tile = false;
    loop {
        let start = out.len();
        append(input, out, 2)?;
        let marker = [out[start], out[start + 1]];
        match marker {
            [0xff, 0xd9] => return Ok(()),
            [0xff, 0x90] => {
                append(input, out, 10)?;
                if out[start + 2..start + 4] != [0, 10] {
                    return Err(invalid("invalid SOT segment length"));
                }
                let size = u32::from_be_bytes(out[start + 6..start + 10].try_into().unwrap());
                if size == 0 {
                    open_tile = true;
                } else {
                    append(
                        input,
                        out,
                        (size as usize)
                            .checked_sub(12)
                            .ok_or_else(|| invalid("short tile-part length"))?,
                    )?;
                }
            }
            [0xff, 0x93] if open_tile => {
                // Psot=0 denotes a final tile running to EOC. Entropy coding
                // reserves marker patterns; the SOP sequence number is opaque.
                loop {
                    append(input, out, 1)?;
                    if out.last() == Some(&0xff) {
                        append(input, out, 1)?;
                        match out.last() {
                            Some(0xd9) => return Ok(()),
                            Some(0x91) => append(input, out, 4)?,
                            _ => {}
                        }
                    }
                }
            }
            [0xff, 0x30..=0x3f] => (),
            [0xff, tag] if (0x50..=0x8f).contains(&tag) => {
                append(input, out, 2)?;
                let n = u16::from_be_bytes([out[start + 2], out[start + 3]]);
                append(
                    input,
                    out,
                    usize::from(
                        n.checked_sub(2)
                            .ok_or_else(|| invalid("invalid JPEG 2000 segment length"))?,
                    ),
                )?;
            }
            _ => return Err(invalid("unexpected JPEG 2000 marker")),
        }
    }
}
fn picture(input: &mut BufByteSource) -> Result<Option<Vec<u8>>> {
    let prefix = input.peek_prefix(4).map_err(ioerr)?;
    if prefix.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::new();
    if prefix == openjp2::J2K_CODESTREAM_MAGIC {
        raw(input, &mut out)?;
    } else if input.peek_prefix(12).map_err(ioerr)? == openjp2::JP2_RFC3745_MAGIC {
        boxed(input, &mut out)?;
    } else {
        return Err(invalid("unrecognized bytes in JPEG 2000 image sequence"));
    }
    Ok(Some(out))
}
struct Sequence {
    clock: Rational,
    reader: BufByteSource,
    header: ContainerHeader,
    health: StreamHealth,
    pending: Option<Vec<u8>>,
    index: i64,
}
impl Demuxer for Sequence {
    fn header(&self) -> &ContainerHeader {
        &self.header
    }
    fn health(&self) -> &StreamHealth {
        &self.health
    }
    fn read_packet(&mut self) -> Result<RecvStatus<Packet>> {
        let (bytes, pos) = if let Some(b) = self.pending.take() {
            (b, 0)
        } else {
            let pos = self.reader.tell();
            let Some(b) = picture(&mut self.reader)? else {
                return Ok(RecvStatus::Eof);
            };
            (b, pos)
        };
        let mut p = Packet::new(Buffer::from_slice(&bytes), TrackId(0), self.clock);
        p.pos = Some(pos);
        p.pts = Timestamp::new(self.index);
        p.dts = p.pts;
        p.duration = 1;
        p.flags = PacketFlags::KEY;
        self.index = self
            .index
            .checked_add(1)
            .ok_or_else(|| invalid("frame count overflow"))?;
        Ok(RecvStatus::Ready(p))
    }
    fn seek(&mut self, target: SeekTarget) -> Result<()> {
        if !self.reader.is_seekable() {
            return Err(Error::not_seekable(
                "j2k_pipe",
                "forward-only JPEG 2000 sequence",
            ));
        }
        self.reader.seek_abs(0).map_err(ioerr)?;
        self.pending = None;
        self.index = 0;
        let tick = target
            .timestamp
            .rescale(
                target.time_base,
                self.clock,
                if target.backward {
                    Rounding::Down
                } else {
                    Rounding::Up
                },
            )
            .get()
            .unwrap_or(0);
        while self.index < tick && picture(&mut self.reader)?.is_some() {
            self.index += 1;
        }
        Ok(())
    }
}

/// Elementary image packets already contain complete coded pictures. Hand
/// them directly to the pipe without a trailer, a spool, or clock rewriting.
pub(crate) struct PipeFactory;
impl MuxerFactory for PipeFactory {
    fn descriptor(&self) -> &MuxerDescriptor {
        &MuxerDescriptor {
            name: "image2pipe",
            long_name: "Encoded image sequence",
            extensions: &[],
            mime_types: &[],
            default_video: CodecId::Mjpeg,
            default_audio: CodecId::None,
        }
    }
    fn create(&self, sink: Box<dyn ByteSink>) -> Result<Box<dyn Muxer>> {
        Ok(Box::new(Pipe { sink, track: None }))
    }
}
struct Pipe {
    sink: Box<dyn ByteSink>,
    track: Option<TrackId>,
}
impl Muxer for Pipe {
    fn write_header(&mut self, h: &ContainerHeader) -> Result<()> {
        let [t] = h.tracks.as_slice() else {
            return Err(invalid("image2pipe requires one coded picture stream"));
        };
        if self.track.is_some()
            || !matches!(
                t.codec_id,
                CodecId::Jpeg2000 | CodecId::Mjpeg | CodecId::Png
            )
        {
            return Err(Error::unsupported(
                "image2pipe",
                "expected JPEG 2000, Motion JPEG or PNG packets",
            ));
        }
        self.track = Some(t.id);
        Ok(())
    }
    fn write_packet(&mut self, p: &Packet) -> Result<()> {
        if self.track != Some(p.track_id) {
            return Err(invalid("unexpected image2pipe track"));
        }
        self.sink
            .write_all(
                p.data
                    .as_slice()
                    .ok_or_else(|| invalid("expected CPU image packet"))?,
            )
            .map_err(ioerr)
    }
    fn finalize(mut self: Box<Self>) -> Result<()> {
        self.sink.flush().map_err(ioerr)
    }
}
