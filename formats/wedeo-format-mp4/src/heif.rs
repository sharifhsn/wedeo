//! Map HEIF coded image items onto the same packet index used for movie tracks.
use super::{StsdEntry, TrackParseState, boxes};
use std::collections::BTreeMap;
use wedeo_core::{BufByteSource, Error, MemorySource, Result, TrackDisposition};
use wedeo_core::{ImageGrid, ImagePresentation, TrackId};

fn bad(s: &'static str) -> Error {
    Error::invalid_data("heif", s)
}
fn unsupported(s: &'static str) -> Error {
    Error::unsupported("heif", s)
}

pub(super) fn still_brand(ftyp: &[u8]) -> bool {
    let mut brands = ftyp
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != 1)
        .map(|(_, b)| b);
    !brands
        .clone()
        .any(|b| matches!(b, b"avis" | b"msf1" | b"hevs" | b"hevm"))
        && brands.any(|b| matches!(b, b"avif" | b"heic" | b"heix" | b"mif1"))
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
    references: Vec<([u8; 4], u32, Vec<u32>)>,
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
    fn extent(&self, id: u32, limit: u64) -> Result<(u64, u32)> {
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
        Ok((pos, size))
    }

    fn references(&mut self, mut r: Reader<'a>) -> Result<()> {
        let (ver, _) = r.full()?;
        if ver > 1 {
            return Err(unsupported("item reference version"));
        }
        while !r.0.is_empty() {
            let (kind, data) = r.atom()?;
            let mut item = Reader(data);
            let id = item.id(ver != 0)?;
            let count = item.uint(2)?;
            if count > 4096 || self.references.len() >= 4096 {
                return Err(bad("too many item references"));
            }
            let mut targets = Vec::new();
            for _ in 0..count {
                targets.push(item.id(ver != 0)?);
            }
            self.references.push((kind, id, targets));
        }
        Ok(())
    }
    fn is_alpha(&self, id: u32) -> bool {
        self.associations
            .get(&id)
            .into_iter()
            .flatten()
            .any(|&(i, _)| {
                self.properties.get(i).is_some_and(|(k, p)| {
                    k == b"auxC"
                        && p.get(4..)
                            .and_then(|b| b.split(|&v| v == 0).next())
                            .is_some_and(|urn| {
                                matches!(
                                    urn,
                                    b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha"
                                        | b"urn:mpeg:hevc:2015:auxid:1"
                                )
                            })
                })
            })
    }
    fn grid(
        &self,
        id: u32,
        rows: &[TrackParseState],
        limit: u64,
        io: &mut BufByteSource,
    ) -> Result<ImageGrid> {
        let locate = |id| {
            rows.iter()
                .position(|t| t.track_id == id)
                .map(|i| TrackId(i as u32))
                .ok_or_else(|| bad("unknown coded tile"))
        };
        if let Some(t) = rows.iter().find(|t| t.track_id == id) {
            return Ok(ImageGrid {
                title: self
                    .items
                    .iter()
                    .find(|(i, _, _)| *i == id)
                    .and_then(|(_, _, name)| {
                        (!name.is_empty()).then(|| String::from_utf8_lossy(name).into_owned())
                    }),
                item_id: id,
                tiled: false,
                width: t.width,
                height: t.height,
                columns: 1,
                tiles: vec![locate(id)?],
            });
        }
        if !self.items.iter().any(|(i, k, _)| *i == id && k == b"grid") {
            return Err(unsupported("derived image type"));
        }
        let (pos, len) = self.extent(id, limit)?;
        if !matches!(len, 8 | 12) {
            return Err(bad("invalid grid descriptor size"));
        }
        let mark = io.tell();
        io.seek_abs(pos).map_err(|e| Error::io("heif/grid", &e))?;
        let data = boxes::read_bytes_vec(io, len as usize)?;
        io.seek_abs(mark).map_err(|e| Error::io("heif/grid", &e))?;
        let mut p = Reader(&data);
        if p.uint(1)? != 0 {
            return Err(unsupported("grid version"));
        }
        let size = match p.uint(1)? {
            0 => 2,
            1 => 4,
            _ => return Err(bad("invalid grid flags")),
        };
        let heights = p.uint(1)? as usize + 1;
        let columns = p.uint(1)? as usize + 1;
        let width = p.uint(size)? as u32;
        let height = p.uint(size)? as u32;
        if !p.0.is_empty()
            || width == 0
            || height == 0
            || u64::from(width) * u64::from(height) > 32 * 1024 * 1024
        {
            return Err(bad("invalid grid dimensions"));
        }
        let (_, _, items) = self
            .references
            .iter()
            .find(|(k, from, _)| k == b"dimg" && *from == id)
            .ok_or_else(|| bad("missing tile references"))?;
        if items.len() != columns * heights {
            return Err(bad("tile count differs from grid"));
        }
        let tiles = items
            .iter()
            .map(|i| locate(*i))
            .collect::<Result<Vec<_>>>()?;
        Ok(ImageGrid {
            title: self
                .items
                .iter()
                .find(|(i, _, _)| *i == id)
                .and_then(|(_, _, name)| {
                    (!name.is_empty()).then(|| String::from_utf8_lossy(name).into_owned())
                }),
            item_id: id,
            tiled: true,
            width,
            height,
            columns,
            tiles,
        })
    }

    fn track(
        &self,
        id: u32,
        kind: [u8; 4],
        limit: u64,
        budget: &mut usize,
    ) -> Result<TrackParseState> {
        let (pos, size) = self.extent(id, limit)?;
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
                b"auxC" => {}
                _ if essential => return Err(unsupported("unknown essential image property")),
                _ => {}
            }
        }
        if t.width == 0 || t.height == 0 || (kind == *b"hvc1" && entry.extradata.is_empty()) {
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

pub(super) struct Index {
    pub tracks: Vec<TrackParseState>,
    pub grids: Vec<ImageGrid>,
    pub presentation: Option<ImagePresentation>,
}

pub(super) fn tracks(data: &[u8], base: u64, limit: u64, io: &mut BufByteSource) -> Result<Index> {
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
            b"iref" => t.references(Reader(payload))?,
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
        }
    }
    let primary = t.primary.ok_or_else(|| bad("missing primary image"))?;
    let mut aux = None;
    for (kind, from, to) in &t.references {
        if kind == b"auxl"
            && to.contains(&primary)
            && t.is_alpha(*from)
            && aux.replace(*from).is_some()
        {
            return Err(bad("multiple auxiliary alpha images"));
        }
    }
    let grids = t
        .items
        .iter()
        .filter(|(_, k, _)| k == b"grid")
        .map(|(id, _, _)| t.grid(*id, &rows, limit, io))
        .collect::<Result<Vec<_>>>()?;
    if aux.is_some() || !rows.iter().any(|r| r.track_id == primary) {
        let mut component = |id| match grids.iter().find(|g| g.item_id == id) {
            Some(g) => Ok(g.clone()),
            None => t.grid(id, &rows, limit, io),
        };
        let color = component(primary)?;
        let alpha = aux.map(component).transpose()?;
        if t.references.iter().any(|(k, from, to)| {
            k == b"prem" && *from == primary && aux.is_some_and(|id| to.contains(&id))
        }) {
            return Err(unsupported("premultiplied auxiliary image presentation"));
        }
        let image = t.track(primary, *b"grid", limit, &mut budget)?;
        let entry = image
            .stsd_entry
            .ok_or_else(|| bad("missing presentation properties"))?;
        let aux_props = aux
            .map(|id| t.track(id, *b"grid", limit, &mut budget))
            .transpose()?;
        let alpha_crop = aux_props
            .as_ref()
            .and_then(|p| p.stsd_entry.as_ref())
            .map_or(wedeo_core::CropRect::ZERO, |p| p.crop);
        let alpha_matrix = aux_props.and_then(|p| p.display_matrix);
        let presentation = ImagePresentation {
            alpha_crop,
            alpha_matrix,
            color,
            alpha,
            crop: entry.crop,
            display_matrix: image.display_matrix,
            sar: entry.sar.unwrap_or(wedeo_core::Rational::new(1, 1)),
        };
        return Ok(Index {
            tracks: rows,
            grids,
            presentation: Some(presentation),
        });
    }
    Ok(Index {
        tracks: rows,
        grids,
        presentation: None,
    })
}
