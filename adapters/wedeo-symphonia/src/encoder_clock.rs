//! Map encoded sample offsets back to input PTS across buffering and priming.
use std::collections::VecDeque;
use wedeo_core::{AudioBlock, Error, Rational, Result, Rounding, Timestamp};

#[derive(Default)]
pub(crate) struct EncoderClock {
    pub samples: i64,
    origin: i64,
    /// Only discontinuities need storage; retire each after its first packet.
    changes: VecDeque<(i64, i64)>,
}

impl EncoderClock {
    pub fn submit(&mut self, block: &AudioBlock) -> Result<()> {
        if block.nb_samples == 0 {
            return Ok(());
        }
        let next = self
            .samples
            .checked_add(i64::from(block.nb_samples))
            .ok_or_else(|| Error::invalid_data("encoder clock", "stream too long"))?;
        let tb = Rational::new(1, block.sample_rate as i32);
        if let Some(t) = block
            .pts
            .rescale(block.time_base, tb, Rounding::NearInf)
            .get()
        {
            let shift = t.saturating_sub(self.samples);
            if self.samples == 0 {
                self.origin = shift;
            } else if self.changes.back().map_or(self.origin, |&(_, delta)| delta) != shift {
                self.changes.push_back((self.samples, shift));
            }
        }
        self.samples = next;
        Ok(())
    }

    pub fn pts(&mut self, offset: i64) -> Timestamp {
        while let Some(&(_, delta)) = self.changes.front().filter(|(start, _)| *start <= offset) {
            self.origin = delta;
            self.changes.pop_front();
        }
        Timestamp::new(self.origin.saturating_add(offset))
    }
}
