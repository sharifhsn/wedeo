//! Input-side Ogg seeks on a pipe. The demuxer discards its buffered packets
//! even when AVIO cannot rewind. Work in physical pages and keep at most the
//! current page and the previous candidate, independently of the seek time.
use super::*;
use crate::ogg_chain::SeekWindow;
use std::sync::atomic::Ordering;

impl Reader {
    fn audio_page(&mut self) -> Result<bool> {
        while self.pending.is_empty() {
            if !self.page()? {
                return Ok(false);
            }
        }
        if self.tracks.values().all(|t| t.eos) {
            let t = &mut self.header.tracks[0];
            let end = self
                .pending
                .back()
                .and_then(|p| super::super::ogg_chain::presented_end(p, t.codec_id))
                .unwrap_or(0);
            t.duration = end;
            self.header.duration = Some(rescale_q(end, t.time_base, TIME_BASE_Q));
        }
        Ok(true)
    }

    fn consume_seek_page(&mut self) -> Result<bool> {
        if !self.audio_page()? {
            return Ok(false);
        }
        self.pending.clear();
        Ok(true)
    }

    // After ogg_reset a Vorbis first packet uses a fresh overlap history.
    fn reset_forward_page(&mut self, codec: CodecId, consumed_end: i64) -> Result<()> {
        let prior_granule = self.tracks.values().next().unwrap().previous_granule;
        let restart = self.src.tell();
        loop {
            if !self.audio_page()? {
                return Ok(());
            }
            // A packet continued from before the reset cannot be submitted.
            self.pending
                .retain(|p| p.pos.is_none_or(|pos| pos >= restart));
            if !self.pending.is_empty() {
                break;
            }
        }
        let state = self.tracks.values().next().unwrap();
        let eos = state.eos;
        if !eos && let Some(clock) = state.clock.as_ref() {
            let mut parser = clock.clone();
            parser.reset();
            let first = self.pending.front_mut().unwrap();
            let dur = parser.duration(first.data.data())?;
            first.pts = Timestamp::new(
                first
                    .pts
                    .raw()
                    .saturating_add(first.duration)
                    .saturating_sub(dur),
            );
            first.dts = first.pts;
            first.duration = dur;
        }
        if codec == CodecId::Flac || eos {
            // A FLAC granule supplies the following page's timestamp. The
            // lapped codecs cannot derive a page start from a trimmed EOS.
            let mut end = consumed_end;
            let limit = state.previous_granule;
            let skip = i64::from(
                self.header.tracks[0]
                    .params
                    .audio()
                    .unwrap()
                    .initial_padding,
            );
            let mut vorbis = state.clock.clone();
            if let Some(c) = vorbis.as_mut() {
                c.reset();
            }
            let mut page_duration = 0i64;
            for pkt in &mut self.pending {
                pkt.pts = Timestamp::NONE;
                pkt.dts = Timestamp::NONE;
                if eos && codec == CodecId::Opus {
                    let n = opus1::packet::nb_samples(pkt.data.data(), opus1::SampleRate::Hz48000)
                        .map_err(bad)? as i64;
                    end = end.saturating_add(n);
                    let cut = (end.saturating_add(skip).saturating_sub(limit)).clamp(0, n);
                    pkt.side_data
                        .retain(|s| !matches!(s, SideData::SampleTrim { .. }));
                    if cut != 0 {
                        pkt.side_data.push(SideData::SampleTrim {
                            skip_start: 0,
                            skip_end: cut as u32,
                        });
                    }
                    pkt.duration = (n - cut).max(1);
                } else if eos && let Some(c) = vorbis.as_mut() {
                    pkt.duration = c.duration(pkt.data.data())?;
                    page_duration += pkt.duration;
                    pkt.side_data
                        .retain(|s| !matches!(s, SideData::SampleTrim { .. }));
                }
            }
            if codec == CodecId::Vorbis && eos {
                let trim = page_duration.saturating_sub(limit.saturating_sub(prior_granule));
                if trim > 0
                    && let Some(last) = self.pending.back_mut()
                {
                    last.side_data.push(SideData::SampleTrim {
                        skip_start: 0,
                        skip_end: u32::try_from(trim).map_err(bad)?,
                    });
                }
            }
        }
        Ok(())
    }

    pub(super) fn seek_forward(
        &mut self,
        tick: i64,
        codec: CodecId,
        window: &SeekWindow,
    ) -> Result<bool> {
        if !self.audio_page()? {
            return Ok(true);
        }
        // A Vorbis page with a zero granule does not provide an index
        // timestamp. Stream analysis reads through it before the seek.
        while codec == CodecId::Vorbis
            && self
                .tracks
                .values()
                .all(|t| !t.eos && t.previous_granule == 0)
        {
            self.consume_seek_page()?;
            if !self.audio_page()? {
                return Ok(true);
            }
        }
        let first = &self.pending[0];
        let first_pos = first.pos.unwrap_or(0);
        let mut consumed_end = first.pts.raw().saturating_add(first.duration);
        if first_pos < window.load(Ordering::Relaxed) {
            let probes = if codec == CodecId::Flac {
                2
            } else {
                usize::from(tick < first.pts.raw())
            };
            self.consume_seek_page()?;
            for _ in 0..probes {
                if !self.audio_page()? {
                    return Ok(true);
                }
                let pkt = &self.pending[0];
                consumed_end = pkt.pts.raw().saturating_add(pkt.duration);
                self.consume_seek_page()?;
            }
            self.reset_forward_page(codec, consumed_end)?;
            return Ok(true);
        }
        if tick <= first.pts.raw() {
            return Ok(true);
        }

        // libavformat's generic index scan reads through the first key packet
        // strictly beyond the target, then retries the format's binary seek.
        let mut previous = VecDeque::new();
        let mut low = (first_pos, first.pts.raw());
        loop {
            let beyond = self.pending.iter().position(|p| p.pts.raw() > tick);
            let n = beyond.unwrap_or(self.pending.len());
            if n > 0 {
                let pkt = &self.pending[n - 1];
                low = (pkt.pos.unwrap_or(0), pkt.pts.raw());
            }
            if let Some(n) = beyond {
                let pkt = &self.pending[n];
                let mut high = (pkt.pos.unwrap_or(0), pkt.pts.raw());
                consumed_end = pkt.pts.raw().saturating_add(pkt.duration);
                if low.0 >= window.load(Ordering::Relaxed) {
                    if n == 0 {
                        previous.append(&mut self.pending);
                        self.pending = previous;
                    }
                    return Ok(true);
                }
                self.consume_seek_page()?;
                // A probe into the unavailable prefix starts at the current
                // physical cursor. FLAC needs the next completed page granule
                // before read_timestamp can obtain the first reported DTS.
                let mut limit = high.0;
                while low.0 < limit && low.1 < tick && tick < high.1 {
                    let span = high.0.saturating_sub(low.0);
                    let den = i128::from(high.1) - i128::from(low.1);
                    let offset =
                        ((i128::from(tick) - i128::from(low.1)) * i128::from(span) + den / 2) / den;
                    let seek = (low.0.saturating_add(offset as u64))
                        .saturating_sub(high.0.saturating_sub(limit))
                        .clamp(low.0 + 1, limit);
                    if codec == CodecId::Flac && !self.consume_seek_page()? {
                        return Ok(true);
                    }
                    if !self.audio_page()? {
                        return Ok(true);
                    }
                    let pkt = &self.pending[0];
                    high = (pkt.pos.unwrap_or(0), pkt.pts.raw());
                    consumed_end = pkt.pts.raw().saturating_add(pkt.duration);
                    self.consume_seek_page()?;
                    limit = seek - 1;
                }
                self.reset_forward_page(codec, consumed_end)?;
                return Ok(true);
            }
            if self.tracks.values().all(|t| t.eos) {
                if low.0 < window.load(Ordering::Relaxed) {
                    self.consume_seek_page()?;
                }
                return Ok(true);
            }
            previous = std::mem::take(&mut self.pending);
            if !self.audio_page()? {
                return Ok(true);
            }
        }
    }
}
