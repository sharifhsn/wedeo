//! Map HEIF coded image items onto the same packet index used for movie tracks.
use super::{StsdEntry, TrackParseState, boxes};
use std::collections::BTreeMap;
use wedeo_core::{BufByteSource, Error, MemorySource, Result, TrackDisposition};

fn bad(s: &'static str) -> Error {
    Error::invalid_data("heif", s)
}
fn unsupported(s: &'static str) -> Error {
    Error::unsupported("heif", s)
}

pub(super) fn still_brand(ftyp: &[u8]) -> bool {
    let brands = ftyp
        .chunks_exact(4)
        .enumerate()
        .filter(|(i, _)| *i != 1)
        .map(|(_, b)| b);
    !brands
        .clone()
        .any(|b| matches!(b, b"avis" | b"msf1" | b"hevs" | b"hevm"))
        && brands
            .into_iter()
            .any(|b| matches!(b, b"avif" | b"heic" | b"heix" | b"mif1"))
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (v, rest) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| bad("short item metadata"))?;
        self.0 = rest;
        Ok(v)
    }
    fn uint(&mut self, n: usize) -> Result<u64> {
        if n > 8 {
            return Err(bad("invalid integer width"));
        }
        Ok(self
            .take(n)?
            .iter()
            .fold(0, |v, b| (v << 8) | u64::from(*b)))
    }
    fn full(&mut self) -> Result<(u8, u32)> {
        Ok((self.uint(1)? as u8, self.uint(3)? as u32))
    }
    fn id(&mut self, wide: bool) -> Result<u32> {
        Ok(self.uint(if wide { 4 } else { 2 })? as u32)
    }
    fn atom(&mut self) -> Result<([u8; 4], &'a [u8])> {
        let size = self.uint(4)?;
        let kind = self.take(4)?.try_into().unwrap();
        let (size, header) = if size == 1 {
            (self.uint(8)?, 16)
        } else {
            (size, 8)
        };
        let payload = if size == 0 {
            self.0.len()
        } else {
            usize::try_from(
                size.checked_sub(header)
                    .ok_or_else(|| bad("invalid item box size"))?,
            )
            .map_err(|_| bad("item box too large"))?
        };
        Ok((kind, self.take(payload)?))
    }
}
type Props<'a> = Vec<([u8; 4], &'a [u8])>;

#[derive(Default)]
struct Table<'a> {
    primary: Option<u32>,
    items: Vec<(u32, [u8; 4], &'a [u8])>,
    extents: BTreeMap<u32, (bool, u64, u32)>,
    properties: Props<'a>,
    associations: BTreeMap<u32, Vec<(usize, bool)>>,
    idat: Option<(u64, u64)>,
}

impl<'a> Table<'a> {
    fn info(&mut self, mut r: Reader<'a>) -> Result<()> {
        let (ver, _) = r.full()?;
        let count = r.id(ver != 0)?;
        if count > 4096 {
            return Err(bad("too many image items"));
        }
        let mut ids = std::collections::BTreeSet::new();
        for _ in 0..count {
            let (kind, data) = r.atom()?;
            if &kind != b"infe" {
                return Err(bad("invalid item info entry"));
            }
            let mut i = Reader(data);
            let (v, _) = i.full()?;
            if !matches!(v, 2 | 3) {
                return Err(unsupported("item info version"));
            }
            let id = i.id(v == 3)?;
            if !ids.insert(id) {
                return Err(bad("duplicate item id"));
            }
            if i.uint(2)? != 0 {
                return Err(unsupported("protected image item"));
            }
            let item_type = i.take(4)?.try_into().unwrap();
            let end =
                i.0.iter()
                    .position(|&b| b == 0)
                    .ok_or_else(|| bad("unterminated item name"))?;
            self.items.push((id, item_type, &i.0[..end]));
        }
        Ok(())
    }
    fn locations(&mut self, mut r: Reader<'a>) -> Result<()> {
        let (v, _) = r.full()?;
        if v > 2 {
            return Err(unsupported("item location version"));
        }
        let a = r.uint(1)? as usize;
        let b = r.uint(1)? as usize;
        let count = r.id(v == 2)?;
        if count > 4096 {
            return Err(bad("too many item locations"));
        }
        for _ in 0..count {
            let id = r.id(v == 2)?;
            let method = if v != 0 { r.uint(2)? } else { 0 };
            if method > 1 || r.uint(2)? != 0 {
                return Err(unsupported("external or derived item location"));
            }
            let base = r.uint(b >> 4)?;
            if r.uint(2)? != 1 {
                return Err(unsupported("image item requires one contiguous extent"));
            }
            if v != 0 {
                r.uint(b & 15)?;
            }
            let offset = base
                .checked_add(r.uint(a >> 4)?)
                .ok_or_else(|| bad("extent overflow"))?;
            let size = u32::try_from(r.uint(a & 15)?).map_err(|_| bad("image extent too large"))?;
            if self
                .extents
                .insert(id, (method == 1, offset, size))
                .is_some()
            {
                return Err(bad("duplicate item location"));
            }
        }
        Ok(())
    }
    fn properties(&mut self, mut r: Reader<'a>) -> Result<()> {
        while !r.0.is_empty() {
            let (k, data) = r.atom()?;
            let mut p = Reader(data);
            match &k {
                b"ipco" => {
                    while !p.0.is_empty() {
                        if self.properties.len() >= 32767 {
                            return Err(bad("too many item properties"));
                        }
                        self.properties.push(p.atom()?);
                    }
                }
                b"ipma" => {
                    let (v, flags) = p.full()?;
                    if v > 1 || flags > 1 {
                        return Err(unsupported("item association version"));
                    }
                    let wide = flags & 1 != 0;
                    let mask = if wide { 32768 } else { 128 };
                    let count = p.uint(4)?;
                    if count > 4096 {
                        return Err(bad("too many item associations"));
                    }
                    for _ in 0..count {
                        let id = p.id(v != 0)?;
                        let n = p.uint(1)?;
                        let props = self.associations.entry(id).or_default();
                        if props.len() + n as usize > 255 {
                            return Err(bad("too many properties per item"));
                        }
                        for _ in 0..n {
                            let value = p.uint(if wide { 2 } else { 1 })?;
                            let index = (value & (mask - 1)) as usize;
                            if index != 0 {
                                props.push((index - 1, value & mask != 0));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
    fn track(
        &self,
        id: u32,
        kind: [u8; 4],
        limit: u64,
        budget: &mut usize,
    ) -> Result<TrackParseState> {
        let &(relative, mut pos, size) = self
            .extents
            .get(&id)
            .ok_or_else(|| bad("missing image extent"))?;
        if relative {
            let (start, len) = self.idat.ok_or_else(|| bad("missing idat"))?;
            if pos.checked_add(u64::from(size)).is_none_or(|v| v > len) {
                return Err(bad("extent outside idat"));
            }
            pos = start
                .checked_add(pos)
                .ok_or_else(|| bad("invalid idat position"))?;
        }
        if size == 0
            || size > 256 * 1024 * 1024
            || pos.checked_add(u64::from(size)).is_none_or(|v| v > limit)
        {
            return Err(bad("invalid image extent"));
        }
        let mut entry = StsdEntry::empty(kind);
        let props = self
            .associations
            .get(&id)
            .ok_or_else(|| bad("missing image properties"))?;
        let mut t = TrackParseState::new();
        for &(idx, _) in props {
            let (k, data) = self
                .properties
                .get(idx)
                .ok_or_else(|| bad("property index outside ipco"))?;
            if k == b"ispe" {
                let mut p = Reader(data);
                p.full()?;
                t.width = p.uint(4)? as u32;
                t.height = p.uint(4)? as u32;
                entry.width = u16::try_from(t.width).map_err(|_| bad("width too large"))?;
                entry.height = u16::try_from(t.height).map_err(|_| bad("height too large"))?;
            }
        }
        let mut angle = 0;
        let mut flip = None;
        for &(idx, essential) in props {
            let (k, data) = self.properties[idx];
            match &k {
                b"irot" => angle = Reader(data).uint(1)? & 3,
                b"imir" => flip = Some(Reader(data).uint(1)? & 1),
                b"av1C" | b"hvcC" | b"colr" | b"clap" | b"pasp" | b"clli" | b"mdcv" => {
                    *budget = budget
                        .checked_sub(data.len())
                        .ok_or_else(|| bad("excessive associated property data"))?;
                    let mut io = BufByteSource::new(Box::new(MemorySource::new(data.to_vec())));
                    boxes::apply_video_property(&mut entry, &k, &mut io, data.len() as u64)?;
                }
                b"pixi" | b"ispe" => {}
                b"auxC" => return Err(unsupported("auxiliary image composition")),
                _ if essential => return Err(unsupported("unknown essential image property")),
                _ => {}
            }
        }
        if t.width == 0 || t.height == 0 || entry.extradata.is_empty() {
            return Err(bad("missing coded image configuration"));
        }
        if angle != 0 || flip.is_some() {
            let (c, s) = [(1, 0), (0, 1), (-1, 0), (0, -1)][angle as usize];
            let x = if flip == Some(1) { -65536 } else { 65536 };
            let y = if flip == Some(0) { -65536 } else { 65536 };
            t.display_matrix = Some([c * x, -s * y, 0, s * x, c * y, 0, 0, 0, 1 << 30]);
        }
        t.track_id = id;
        t.handler_type = *b"vide";
        t.timescale = 1;
        t.duration = 1;
        t.disposition
            .set(TrackDisposition::DEFAULT, self.primary == Some(id));
        t.stsd_entry = Some(entry);
        t.stts.push((1, 1));
        t.stsc.push((1, 1, 1));
        t.fixed_sample_size = size;
        t.size_count = 1;
        t.chunk_offsets.push(pos);
        Ok(t)
    }
}

pub(super) fn tracks(data: &[u8], base: u64, limit: u64) -> Result<Vec<TrackParseState>> {
    let mut r = Reader(data);
    let (v, _) = r.full()?;
    if v != 0 {
        return Err(unsupported("item metadata version"));
    }
    let mut t = Table::default();
    while !r.0.is_empty() {
        let (kind, payload) = r.atom()?;
        match &kind {
            b"pitm" => {
                let mut p = Reader(payload);
                let (v, _) = p.full()?;
                t.primary = Some(p.id(v != 0)?);
            }
            b"iinf" => t.info(Reader(payload))?,
            b"iloc" => t.locations(Reader(payload))?,
            b"iprp" => t.properties(Reader(payload))?,
            b"idat" => {
                t.idat = Some((
                    base + (data.len() - r.0.len() - payload.len()) as u64,
                    payload.len() as u64,
                ))
            }
            _ => {}
        }
    }
    let mut rows = Vec::new();
    let mut budget = 32 * 1024 * 1024;
    for &(id, kind, name) in &t.items {
        if matches!(&kind, b"av01" | b"hvc1") {
            let mut track = t.track(id, kind, limit, &mut budget)?;
            if !name.is_empty() {
                track.title = Some(String::from_utf8_lossy(name).into_owned());
            }
            rows.push(track);
        } else if t.primary == Some(id) {
            return Err(unsupported("derived primary image"));
        }
    }
    if !rows.iter().any(|r| Some(r.track_id) == t.primary) {
        return Err(bad("missing primary coded image"));
    }
    Ok(rows)
}
