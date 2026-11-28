//! FFmpeg counts rejected PCM tails against decoded frames before choosing its exit status.
//! The native PCM decoder keeps reporting each partial block in its health ledger.
use wedeo::core::*;

#[derive(Clone, Copy, Debug)]
pub(crate) struct PcmErrors {
    pub max_rate: f32,
    pub exit_on_error: bool,
}
impl Default for PcmErrors {
    fn default() -> Self {
        Self {
            max_rate: 2.0 / 3.0,
            exit_on_error: false,
        }
    }
}

pub(crate) fn for_decoder(
    inner: Box<dyn Decoder>,
    codec: CodecId,
    options: Option<PcmErrors>,
) -> Box<dyn Decoder> {
    if let Some(options) = options
        && codec.pcm_coded_bytes().is_some()
    {
        Box::new(Checked {
            inner,
            options,
            frames: 0,
            errors: 0,
        })
    } else {
        inner
    }
}

const RATE_ERROR: &str = "ffmpeg/pcm_error_rate";
const FIRST_ERROR: &str = "ffmpeg/pcm_xerror";
pub(crate) fn exit_code(error: &Error) -> i32 {
    match error.component {
        RATE_ERROR => 69,
        // movenc header errors and fatal nonmonotonic DTS return AVERROR(EINVAL).
        "ffmpeg/mux" | "ffmpeg/codec" if error.kind == ErrorKind::InvalidArgument => -22,
        // AVERROR_INVALIDDATA returned by ffmpeg's command-line main.
        FIRST_ERROR => -i32::from_le_bytes(*b"INDA"),
        _ => 1,
    }
}

struct Checked {
    inner: Box<dyn Decoder>,
    options: PcmErrors,
    frames: u64,
    errors: u64,
}
impl Decoder for Checked {
    fn send_packet(&mut self, pkt: Option<&Packet>) -> Result<SendStatus> {
        // Forward any complete frames from the preceding packet before surfacing its tail.
        if self.options.exit_on_error && self.errors > 0 {
            return Err(Error::invalid_data(
                FIRST_ERROR,
                "incomplete PCM sample frame",
            ));
        }
        let before = self.inner.health().corrupt_packets;
        let result = self.inner.send_packet(pkt);
        let errors = self.inner.health().corrupt_packets.saturating_sub(before);
        self.errors += errors;
        match result {
            Err(err) if errors != 0 && err.kind == ErrorKind::InvalidData => {
                Ok(SendStatus::Accepted)
            }
            other => other,
        }
    }
    fn receive(&mut self) -> Result<RecvStatus<MediaUnit>> {
        let unit = self.inner.receive()?;
        match &unit {
            RecvStatus::Ready(_) => self.frames += 1,
            RecvStatus::Eof => {
                let total = self.frames + self.errors;
                let rate = if total == 0 {
                    0.0
                } else {
                    self.errors as f32 / total as f32
                };
                if rate > self.options.max_rate {
                    return Err(Error::invalid_data(
                        RATE_ERROR,
                        format!(
                            "{} PCM decode errors in {} decoded frames",
                            self.errors, self.frames
                        ),
                    ));
                }
            }
            _ => {}
        }
        Ok(unit)
    }
    fn flush(&mut self) {
        self.inner.flush();
        self.frames = 0;
        self.errors = 0;
    }
    fn health(&self) -> &StreamHealth {
        self.inner.health()
    }
}
