//! Ogg packet-copy seeks retain the preroll of the physical page chosen by
//! libavformat/oggdec.c. Playback seeks separately trim to the sample.
use super::*;

impl Reader {
    pub(super) fn copy_seek(&mut self, movie_us: i64) -> Result<bool> {
        let [track] = self.header.tracks.as_slice() else {
            return Ok(false);
        };
        if !self.src.is_seekable() {
            return Ok(false);
        }
        let tick = rescale_q(movie_us, TIME_BASE_Q, track.time_base);
        let codec = track.codec_id;
        let rate = i64::from(track.time_base.den);
        if codec == CodecId::Flac && self.seek_flac_page(tick)? {
            return Ok(true);
        }
        let mut bisected = self.position_before(tick, rate, codec == CodecId::Opus)?;
        let mut anchor = VecDeque::new();
        loop {
            if let Some(first) = self.pending.front_mut() {
                // Opus and Vorbis reconstruct a page start by subtracting its
                // coded duration from its granule. A trimmed EOS granule cannot
                // independently anchor that page after a demuxer reset.
                let state = self.tracks.values().next().unwrap();
                let unanchored_eos = codec != CodecId::Flac && state.eos;
                // vorbis_packet resets the overlap history when starting on
                // a new page. Its first packet can change duration while the
                // second packet's timestamp stays anchored to the granule.
                let mut duration = first.duration;
                if !state.eos
                    && let Some(mut clock) = state.clock.clone()
                {
                    clock.reset();
                    duration = clock.duration(first.data.data())?;
                }
                let start = first.pts.raw().saturating_add(first.duration - duration);
                if start > tick || unanchored_eos {
                    if !anchor.is_empty() {
                        break;
                    }
                    if bisected {
                        // A long page may span the whole bisection preroll.
                        self.rewind()?;
                        bisected = false;
                        continue;
                    }
                }
                first.duration = duration;
                first.pts = Timestamp::new(start);
                first.dts = first.pts;
                anchor = std::mem::take(&mut self.pending);
            }
            if !self.page()? {
                break;
            }
        }
        anchor.append(&mut self.pending);
        self.pending = anchor;
        Ok(true)
    }

    fn seek_flac_page(&mut self, tick: i64) -> Result<bool> {
        let Some(size) = self.src.size_hint() else {
            return Ok(false);
        };
        self.rewind()?;
        while self.pending.is_empty() {
            if !self.page()? {
                return Ok(true);
            }
        }
        let first = self.pending.front().unwrap();
        let Some(pos) = first.pos else {
            return Ok(false);
        };
        let serial = *self.tracks.keys().next().unwrap();
        let low = Anchor {
            pos,
            pts: first.pts.raw(),
        };
        if tick <= low.pts {
            return Ok(true);
        }
        let resume = self.src.tell();
        let Some(anchor) = find_flac_anchor(&mut self.src, size, serial, low, tick)? else {
            return Ok(false);
        };
        if anchor.pos == low.pos {
            self.src.seek_abs(resume).map_err(bad)?;
            return Ok(true);
        }
        self.src.seek_abs(anchor.pos).map_err(bad)?;
        self.reset_at_page(serial, anchor.pts);
        Ok(true)
    }
}

#[derive(Clone, Copy)]
struct Anchor {
    pos: u64,
    pts: i64,
}

// A FLAC page's granule dates the first frame on the following page. From
// an arbitrary byte offset a demuxer must finish one page to learn that PTS.
// Bound the lookahead to two maximum-sized pages and the following header.
const PAGE_MAX: u64 = 27 + 255 + 255 * 255;

fn probe(
    src: &mut BufByteSource,
    start: u64,
    size: u64,
    serial: u32,
    tail: bool,
) -> Result<Option<Anchor>> {
    src.seek_abs(start).map_err(bad)?;
    let mut bytes = vec![0; (size - start).min(2 * PAGE_MAX + 27) as usize];
    src.read_exact(&mut bytes).map_err(bad)?;
    let mut at = 0;
    while let Some(offset) = bytes[at..].windows(5).position(|w| w == b"OggS\0") {
        at += offset;
        let page = &bytes[at..];
        let Some(n) = checked_page_size(page) else {
            at += 1;
            continue;
        };
        let next = page.get(n..n + 27);
        if page[14..18] == serial.to_le_bytes()
            && let Some(next) = next
            && &next[..5] == b"OggS\0"
            && next[14..18] == serial.to_le_bytes()
            && (!tail || next[5] & 4 != 0)
        {
            let pts = i64::from_le_bytes(page[6..14].try_into().unwrap());
            // Continued packets and empty pages need the regular packet reader.
            if pts < 0 || next[5] & 3 != 0 || next[26] == 0 {
                return Ok(None);
            }
            return Ok(Some(Anchor {
                pos: start + (at + n) as u64,
                pts,
            }));
        }
        at += n;
    }
    Ok(None)
}

// ff_gen_search interpolates byte positions and bisects when a probe repeats
// the upper bound. Its FLAC result can include a whole extra page of preroll.
fn find_flac_anchor(
    src: &mut BufByteSource,
    size: u64,
    serial: u32,
    mut low: Anchor,
    tick: i64,
) -> Result<Option<Anchor>> {
    let Some(mut high) = probe(src, size.saturating_sub(2 * PAGE_MAX), size, serial, true)? else {
        return Ok(None);
    };
    if high.pts <= tick {
        return Ok(Some(high));
    }
    let mut limit = high.pos;
    let mut repeats = 0;
    while low.pos < limit && low.pts < tick && tick < high.pts {
        let start = match repeats {
            0 => {
                let span = i128::from(high.pts) - i128::from(low.pts);
                let ratio =
                    (i128::from(tick) - i128::from(low.pts)) * i128::from(high.pos - low.pos);
                (low.pos + ((ratio + span / 2) / span) as u64).saturating_sub(high.pos - limit)
            }
            1 => low.pos.midpoint(limit),
            _ => low.pos,
        }
        .clamp(low.pos + 1, limit);
        let Some(hit) = probe(src, start, size, serial, false)? else {
            return Ok(None);
        };
        if hit.pos <= low.pos || hit.pos > high.pos || hit.pts < low.pts || hit.pts > high.pts {
            return Ok(None);
        }
        repeats = if hit.pos == high.pos { repeats + 1 } else { 0 };
        if tick <= hit.pts {
            limit = start - 1;
            high = hit;
        }
        if tick >= hit.pts {
            low = hit;
        }
    }
    Ok(Some(low))
}
