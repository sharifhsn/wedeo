//! Search physical PES DTS anchors, matching mpegps_read_dts and FFmpeg input seek preroll.
use super::*;
impl Reader {
    fn next_anchor(
        &mut self,
        mut pos: u64,
        limit: u64,
        pid: u16,
        origin: i64,
    ) -> Result<Option<(u64, i64)>> {
        let code = if pid < 256 { 0xbd } else { pid as u8 };
        self.src.seek_abs(pos).map_err(ioe)?;
        while pos < limit {
            let count = (limit - pos).saturating_add(3).min(8192) as usize;
            let data = self.src.peek_prefix(count).map_err(ioe)?;
            if data.len() < 4 {
                break;
            }
            let Some(offset) = data.windows(4).position(|x| x == [0, 0, 1, code]) else {
                let skip = data.len() - 3;
                self.src.skip(skip as u64).map_err(ioe)?;
                pos += skip as u64;
                continue;
            };
            self.src.skip(offset as u64).map_err(ioe)?;
            pos += offset as u64;
            // Three flag bytes plus at most 255 optional bytes, and the private substream id.
            let head = self.src.peek_prefix(272).map_err(ioe)?;
            if head.len() < 6 {
                break;
            }
            let n = usize::from(u16::from_be_bytes([head[4], head[5]]));
            let end = if n == 0 {
                head.len()
            } else {
                (6 + n).min(head.len())
            };
            if let Ok(p) = unpack(&head[6..end])
                && (pid >= 256 || p.bytes.first() == Some(&(pid as u8)))
                && let Some(dts) = p.dts.or(p.pts)
            {
                return Ok(Some((
                    pos,
                    super::super::pes::unwrap_clock(dts, Some(origin)),
                )));
            }
            self.src.skip(4).map_err(ioe)?;
            pos += 4;
        }
        Ok(None)
    }
    fn find_anchor(
        &mut self,
        size: u64,
        pid: u16,
        origin: i64,
        wanted: i64,
    ) -> Result<Option<(u64, i64)>> {
        let Some(mut best) = self.next_anchor(0, size, pid, origin)? else {
            return Ok(None);
        };
        let (mut lo, mut hi) = (best.0 + 4, size);
        while lo < hi && best.1 < wanted {
            let mid = lo + (hi - lo) / 2;
            match self.next_anchor(mid, hi, pid, origin)? {
                Some(anchor) if anchor.1 <= wanted => {
                    lo = anchor.0 + 4;
                    best = anchor;
                }
                _ => hi = mid,
            }
        }
        Ok(Some(best))
    }
    pub(super) fn position_at_pes(&mut self, movie_us: i64) -> Result<bool> {
        if !self.src.is_seekable() {
            return Ok(false);
        }
        let Some(size) = self.src.size_hint() else {
            return Ok(false);
        };
        let Some(i) = self.header.seek_reference_track() else {
            return Ok(false);
        };
        let t = &self.header.tracks[i];
        let pid = t.id.0 as u16;
        let origin = t.start_time.get().unwrap_or(0);
        let wanted = rescale_q(
            movie_us.saturating_sub(if self.reordered { 3_000_000 / 23 } else { 0 }),
            TIME_BASE_Q,
            CLOCK,
        );
        let saved = self.src.tell();
        let best = match self.find_anchor(size, pid, origin, wanted) {
            Ok(Some(best)) => best,
            other => {
                self.src.seek_abs(saved).map_err(ioe)?;
                return other.map(|_| false);
            }
        };
        self.src.seek_abs(best.0).map_err(ioe)?;
        self.eof = false;
        self.packets.clear();
        self.direct_clocks.clear();
        for slot in self.tracks.iter_mut().flatten() {
            let (mut fresh, _) = PesStream::new(slot.stream.clone(), self.report)?;
            fresh.restart_at(best.1);
            fresh.program_audio_preroll(self.seek_decode);
            *slot = fresh;
        }
        Ok(true)
    }
}
