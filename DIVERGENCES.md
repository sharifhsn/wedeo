# Wedeo vs FFmpeg: Behavioral Divergences

This document tracks known differences between wedeo and FFmpeg's behavior.
The audio comparisons below identify their reference build and the scope of each check.

## Adding alpha to unscaled deep planar RGB

On FFmpeg 9.1 commit `74e439359`, converting tightly packed `gbrp16le` to `gbrap16le` at unchanged dimensions can drop the second half of each color row. In `libswscale/swscale_unscaled.c`, `planarRgbToplanarRgbWrapper` passes the pixel width to the byte-count parameter of `ff_copyPlane`. Wedeo retains every source color byte and adds an opaque 16-bit alpha plane. The `--edges` cases in `scripts/check_raw_rgb_scale.py` record both engines’ hashes and a third hash computed directly from the source and opaque alpha. These cases stay outside exact FFmpeg parity counts.

## Animated GIF packets

The GIF demuxer emits one compressed image per packet as soon as its final data sub-block arrives. FFmpeg 9.1 includes the one-byte GIF trailer in the final packet. Wedeo consumes the trailer at end of stream, so a bounded export can finish while its input pipe is open. The last packet's size and hash reflect that difference. Displayed canvases and centisecond presentation times can be compared directly. Wedeo reads a finite animation once, requires image rectangles inside the logical screen, and omits FFmpeg’s estimated `r_frame_rate` for variable-delay GIFs.

## AVI input seeks

An explicit zero seek on the tested reordered MPEG-4 AVIs starts at the original first picture and audio sample in Wedeo. FFmpeg 9.1's negative decoder-preroll seek can resume later on the same inputs. Beyond EOF Wedeo returns an empty excerpt; FFmpeg returned one buffered picture on two variants of a short B-frame capture. The AVI comparison driver records the exact results for each case. Normal decode, interior seeks, packet reporting and file/pipe output have independent checks.

## Headerless PCM

The FFmpeg interface reads and writes the 21 raw PCM formats in FFmpeg 9.1's `libavformat/pcmdec.c` and `pcmenc.c`. The input-only `sln` format defaults to 8 kHz mono. The other formats default to 44.1 kHz mono. Use explicit `-f` for generic filenames and pipes. Raw sample data alone cannot identify its encoding.

`scripts/check_raw_pcm.py` compares the full signed 16-bit input ramp, arbitrary coded bytes, full-width decoded samples, file and pipe paths, and partial-frame process exits with FFmpeg. The VIDC encoder matches FFmpeg's table, which uses only five output byte values across that ramp. Stream copy preserves all 256 possible source codewords.

The FFprobe-compatible CLI streams packet records and hashes. On raw PCM, `-sample_rate` sets the stream clock while codec-side `-ar` sets the sample rate used to interpret the bytes. `scripts/check_ffprobe_packets.py` exercises files, nonseekable pipes, partial frames, selected streams, and the two clocks. Packet grouping and gapless side data still differ on some edited, multichannel and very short container tracks. Packet counts and decoded frame counts are separate measurements. Native `inspect --decoded-proof` provides decoded track receipts.

## MP4 and MOV audio edits

For a single normal-rate audio edit, the reader retains the packet that crosses the out-point and the entry needed for decoder preroll before the in-point. Grouped PCM can therefore decode beyond its declared final packet duration. `inspect --verify` includes stored packets outside the edit. For FLAC, `--decoded-proof` reports the number of checked frame CRCs alongside the sample count and hash of the presented audio.

The regression in `scripts/check_audio_origins.py` also checks long FLAC and ALAC edits against the known source samples and a single FFmpeg decoder thread. With the local FFmpeg 9.1 reference, the same 8,193-sample lossless excerpt produced different lengths with one, two, four and eight decoder threads. Wedeo preserves the source excerpt in this case. For nonfragmented audio with normal-rate disjoint, repeated or reversed edits, the reader follows FFmpeg’s edited packet order and decoder preroll. An interior empty edit advances presentation time. A decoded raw soundtrack contains the emitted samples without an inserted silence buffer. MP4-to-MP4 packet copy retains the original media and edit list, including when a separate output decodes the same track. A nonseekable native input replays required bytes from anonymous temporary storage. Decoded proofs hash the ordered presentation while counting FLAC CRCs over the stored frames once. `scripts/check_mov_sequences.py` compares these paths with file-backed source data. Playback-rate changes and fragmented edit sequences remain separate cases.

## Channel Detection

### AAC channel configuration

The native MP4 reader parses the MPEG-4 AudioSpecificConfig in `esds`.
For ordinary AAC-LC this supplies the actual channel layout even when
the `mp4a` entry declares two channels for a mono track.

The AAC-LC encoder uses the MDCT and spectral Huffman writer from rusty_aac 2.3.0. The runtime
regression encodes 34 speaker layouts into MP4, Matroska and ADTS, then
checks each decoded speaker against its own source signal. Coverage includes
2.1, 3.1, 4.1, quad, front and back 6.1, 7.0, octagonal, standard 7.1, and both 7.1 wide layouts. Wedeo uses a
program configuration element (PCE) when an indexed configuration would lose
the input speaker positions. FFmpeg 9.1 assigns back speakers to some of the
same side-surround inputs. Its default boxed 7.1 uses configuration 12, which
exceeds the three-bit ADTS field, so the 7.1 ADTS reference uses
`-aac_pce 1`.

The FFmpeg interface accepts stream-specific `-cutoff`, `-aac_pce`, `-aac_pns` and
`-profile:a`. MPEG-2 LC disables perceptual noise substitution. Selecting
an unsupported encoder profile returns an error before writing the output.

MP4 edits and Matroska CodecDelay/DiscardPadding express AAC priming and
tail padding. Raw ADTS has neither field and retains the full coded windows.
ADTS stream copy checks include reference-authored program configs through
7.1, file-to-stdout and stdin-to-stdout. An encoder request for an unsupported
speaker layout fails. The CLI budgets fresh wide-layout ADTS encodes for the 8,191-byte frame limit,
including the transport header and first-frame PCE. Each element’s bit reservoir
respects its share of the available space. When the requested average rate is
unrepresentable, the encoder uses the transport ceiling. MP4 and Matroska keep
their codec-level budgets. Copying an oversized existing AAC packet to ADTS
returns an error. ADTS with multiple raw data blocks or a midstream config
change also fails. Encoding is qualified for AAC-LC. Full-range mono and paired elements use separate budgets in surround streams.
Below 96 kb/s per full-range element channel, the streaming backend applies a
36 dB signal-to-mask target. At higher rates Wedeo brackets the quantizer gain
against the measured Huffman cost, then refines individual bands by distortion
reduction per added bit. It switches between long and short windows for attacks.
The high-rate default bandwidth uses FFmpeg 9.1’s NMR cutoff table and the whole
program bitrate. A positive `-cutoff` sets the requested bandwidth in Hz.

With `-aac_rc abr`, the AAC-LC encoder adjusts its noise target using the
actual size of each complete access unit across all channels. Quieter sections
can save bits for harder sections. The controller limits debt and corrects
the target gradually, so a short interval can differ from the requested mean.
`-aac_rc cbr` selects the ordinary bitrate path. A nonnegative `-q:a` selects
quality mode in either setting.

For AAC, `-q:a`, `-aq` and `-qscale:a` request variable-rate quality encoding.
Higher positive values lower the target noise relative to the masking threshold.
A coarse and fine scalefactor trellis compares reconstructed spectral error,
Huffman cost and the cost of adjacent gain differences. A quality target
controls the frame, while the codec and ADTS budgets bound the emitted size.
Actual
bitrate, unshifted sample-domain error and presentation lengths are measured
separately. The dedicated LFE path uses the low long-window scalefactor bands from FFmpeg’s AAC encoder. Height layouts through 7.1.6 and 9.1.4 use the CRC-protected PCE height extension. Nonadjacent top pairs use two single-channel elements to keep the intervening top center in the correct output position. Reference-authored 7.2.3 and 9.1.6 AAC can also be decoded and re-encoded from their complete PCEs, including the second LFE and elevated sides. For WAVE input with no stored speaker mask, the FFmpeg interface accepts `-ch_layout` before `-i`. Its `-guess_layout_max` option limits count-based guessing. ISO PCM sample entries carry the declared speaker order in the `chnl` box. MOV, AIFF and CAF retain representable assignments through Core Audio layout tags, bitmaps or ordered descriptions. An AAC decoder derives its final speaker order from the coded program. The high-rate regression checks complete decoded signals, packet clocks, energy before a sudden onset and independent stream cutoffs. Perceptual equivalence remains unmeasured.

The decoder also supports AAC Main, LTP, HE-AAC, HE-AACv2, LD and ELD without
low-delay SBR. The CLI regression opens independent bitstreams, including
active prediction, in-band SBR, parametric stereo, and CRC-protected ADTS
copy. SBR synthesis still has content-dependent sample differences from
FFmpeg. A bounded first-packet probe resolves implicit extensions before
negotiating PCM. Stream configuration changes after discovery remain open.

For MP4-to-Matroska AAC copy, Wedeo converts the MP4 edit start from track
ticks to decoded sample units before writing CodecDelay. FFmpeg n9.1 copies
the numerical track-tick count on the tested dual-rate HE input. At 24 kHz
media time and 48 kHz PCM, a 2,048-tick edit requires skipping 4,096 samples.
Wedeo preserves the source presentation, while FFmpeg's Matroska copy emits
2,048 additional leading samples. Both outputs retain the coded access units.

### Opus channel configuration

The native Matroska reader uses OpusHead for channel count, speaker layout
and the 48 kHz presentation clock. Mapping family 1 uses the standardized
speaker order. Family 255 carries discrete channels without named speaker
positions. The Ogg and MP4 paths preserve this distinction on readback.

### Mono representation

**FFmpeg**: Mono is represented as `FrontCenter` (FC) in all contexts.

**Wedeo**: Symphonia reports mono as `FRONT_LEFT` with count=1 for formats
that lack explicit channel mapping (e.g., basic WAV without
WAVEFORMATEXTENSIBLE). We special-case this in `channels_to_layout()` to
return `ChannelLayout::mono()` (FC), matching FFmpeg.

## Packet Boundaries

### Sun AU

Wedeo reads, writes and stream-copies AU signed PCM (8/16/24/32 bits),
IEEE float (32/64 bits), and G.711 A-law and mu-law. Indexed files and
unknown-size pipes use the same packet clock. The AU regression compares
whole files, annotations, packet clocks, seeking, and decoded samples.
G.722 and G.726 AU tags still require a codec implementation.

### WAV packet boundaries and compressed blocks

For PCM, G.711, MS ADPCM and IMA WAV, Wedeo uses FFmpeg's nominal bitrate
and aligned, power-of-two block count per packet. The packet oracle compares
actual framecrc records, including PTS, DTS, duration, size, flags and CRC.
Packet duration covers whole ADPCM blocks. A packet containing only a short
final block has unknown timestamps and a zero duration field. The decoder
counts the actual recoverable samples through EOS.

The native WAV reader and Symphonia adapter share block geometry. MS ADPCM
uses Symphonia's decoder. IMA WAV uses FFmpeg 9.1's term-by-term predictor
rounding, which differs from FFmpeg 7.1.5 and Symphonia 0.5. Mono and stereo
2-, 3-, 4- and 5-bit IMA blocks are covered by full-width PCM comparisons.
ALAC decoding also accepts the legacy CAF `frma`/`alac` cookie as well as
the compact config. MP4 stream copy wraps the extracted configuration in
one ALAC FullBox, including on repeated remuxes. WAV stream copy retains the ADPCM format extension and
compressed data, and writes the decoded frame count to the seekable output's
fact chunk.

### IMA WAV and Microsoft ADPCM output

The native CLI encodes 4-bit `adpcm_ima_wav` and `adpcm_ms` in WAV, Matroska,
CAF and QuickTime MOV. The WAV block size defaults to 1,024 bytes and accepts
powers of two from 32 through 8,192. `-trellis 0` uses the reference greedy
decision. Depths 1 through 16 use a bounded search with 128-sample traceback
intervals. The Apple IMA4 encoder retains its Rust library path at depth zero
and supports the trellis option too.

```sh
wedeo ffmpeg -i input.wav -c:a adpcm_ima_wav -block_size 512 output.wav
wedeo ffmpeg -i input.wav -c:a adpcm_ms -trellis 3 output.mka
```

A seekable WAV records the input frame count in its fact chunk and stores a
complete final ADPCM block padded with silence. Both decoders can therefore
emit more PCM frames from WAV than the fact count. Matroska and indexed CAF
can trim the exact padding. For short or highly padded WAVs, FFmpeg's WAV
reader can reject a correct fact count as implausible and estimate duration
from byte size. Wedeo exposes the supplied count and independently reports
the actual decoder output through `inspect --decoded-proof`.

Classic QuickTime can index these codecs in decoded PCM ticks. The reader
maps the chunk table back to complete compressed blocks. Above the 16.16
rate limit Wedeo writes a version-two description with the coded block's
actual byte and frame counts. Some 96 kHz MOVs produced by FFmpeg n9.1
gave incomplete PCM or an error in its own reader. Wedeo recovered the
reference WAV's entire coded waveform from the tested MOVs.

Fixed-block CAF files written to seekable sinks put the trim table before
the media, so a pipe reader knows both trims before emitting audio. The
native reader stages finite compressed CAF with a trailing table in an
anonymous temporary file. Live CAF with an unknown data length exposes
whole blocks. Browser builds do not stage input on disk.

### Apple Lossless

The general CLI encodes ALAC in M4A/MP4, MOV, Matroska and CAF. The FFmpeg
interface accepts `-compression_level 0` (verbatim), `1` (fixed initial
predictor) and `2` (per-block Levinson predictor, the default). The input
format selects 16 or 24 encoded bits, as in FFmpeg n9.1. S32 input to the
24-bit encoder discards eight low bits. All eight coded speaker configurations
are supported; other input layouts use the negotiated mix. Symphonia handles
decoding, including the distinct channel ordering required for seven and
eight speakers. The process gate checks packet payloads, clocks, layout,
end-of-stream sample counts, and hashes of full decoded PCM.

Variable-size ALAC CAF output requires a seekable sink. Wedeo writes both
packet size and actual sample count in the CAF table. This preserves a short
final packet when reopened by FFmpeg; a fixed-frame CAF table with a
remainder can make FFmpeg subtract padding from already-short decoded audio.
The native CLI reads tail-indexed ALAC CAF on stdin by buffering the compressed
input in an anonymous temporary file before decoding. This incurs disk I/O
and delays the first output until EOF. The browser build has no filesystem
spooling path. MP4 and Matroska support ALAC stdout.

### PCM sample widths, mixing and resampling

The native CLI compares complete output against the pinned FFmpeg build
for all 36 pairs among U8, S16, S24, S32, F32 and F64 WAV input and output.
Same-rate S16 channel mixing uses FFmpeg's Q15 coefficients and rounding.
The regression covers nine source layouts feeding mono, stereo, 5.1 and
7.1, plus every half-integer midpoint for F32 to S16. Run
`python3 scripts/check_audio_conversion.py --wedeo target/debug/wedeo`
after building the pinned oracle.

Wedeo orders rate conversion and mixing with FFmpeg's channel-count and
rate rule. On x86-64-v3 processors it uses Fearless SIMD for the eight-lane
F32 and four-lane F64 fused multiply-add and horizontal reduction. Set
`WEDEO_SCALAR_RESAMPLE=1` before opening a conversion to select the portable
filter and compare with FFmpeg's `-cpuflags 0`. Other architectures currently
use the portable filter.

The command above compares all PCM bytes on 84 short inputs (including
empty output at EOS) and 30 longer rate, layout and precision combinations,
plus 20 U8/S16 conversions, using both references on the Ryzen 5600X.
The low-bit-depth path quantizes the filter taps to signed Q15, applies
integer phase interpolation and writes the signed high byte for U8.
Coverage includes fractional-phase
interpolation at 48,001 and 32,771 Hz. Other CPU backends need native testing.

### MP3 gapless trimming

Symphonia applies the LAME/Xing gapless information. The MP3 oracle checks
the entire unshifted decoded output against FFmpeg 9.1's floating-point
MP3 decoder, including an exact sample count and SNR above 100 dB on
the generated 44.1 kHz stereo fixture.

### AAC framing, clocks and padding

ADTS supplies transport headers and a sample count. Wedeo removes the
7- or 9-byte header and feeds a raw AAC access unit plus AudioSpecificConfig
to Symphonia. Multiple raw blocks per header and in-band program
configuration currently return an unsupported-format error.

Classic MP4 stream copy uses a sample-rate clock for AAC from Matroska,
including a delayed audio start. The regression checks every payload,
audio PTS, DTS and duration on both tracks, then compares all decoded PCM
with an FFmpeg remux. Run with a local build:

```sh
cargo build --locked -p wedeo-cli
python3 scripts/check_multitrack_remux.py --wedeo target/debug/wedeo
```

Native M4A decode uses a single normal-rate edit for priming and the final
classic MP4 packet duration for trailing padding. FFmpeg 9.1 applies that
final trim. On the November 2026 Matroska fixture FFmpeg 7.1.5 returns
97,280 mono samples from either MP4, and 9.1 returns 97,264 from either.
The ADTS and M4A decoder oracle checks the complete output at its
original alignment. Multi-edit playback and fragmented MP4 tail trimming
remain outside that gate.

The source comparisons are in `FFmpeg/libavcodec/bsf/aac_adtstoasc.c`,
`FFmpeg/fftools/ffmpeg_mux.c` (`mux_fixup_ts`),
`FFmpeg/libavutil/mathematics.c` (`av_rescale_delta`), and
`FFmpeg/libavformat/mov.c` and `movenc.c` (sample tables and edit lists).

## Decoder Implementation Differences

### Opus decoder quality

Wedeo uses the Rust `opus1` decoder. For indexed Ogg Opus files the
adapter applies OpusHead pre-skip and terminal granule padding independently.
On the six-second stereo fixture Wedeo and FFmpeg emit 288,000 sample frames;
the largest S16 difference is one unit. On the retained mono speech fixture
the unshifted float samples match FFmpeg 7.1.5's libopus decoder exactly.
The same samples measure 19.45 dB SNR against FFmpeg's native Opus decoder.
FFmpeg's native SILK path uses libswresample. Native hybrid decoding on the
mixed fixture measures 31.15 dB SNR.

Family-1 surround output follows native speaker order for one through eight
channels. Wedeo applies the signed OpusHead output gain through the decoder.
A six-channel Matroska copy preserved every packet and decoded byte with
FFmpeg, including CodecDelay and final DiscardPadding.

On a forward-only source the adapter obtains the final granule directly from
the CRC-checked EOS page. It retains at most the 282-byte header and lacing
table per page. A 3 ms stream yields the same 144 samples as the indexed
reader, including when input headers and packets span short reads.

### Vorbis floating-point precision

**FFmpeg**: Internal Vorbis decoder compiled with platform-specific float
instruction scheduling.

**Wedeo**: Symphonia's Vorbis decoder is pure Rust. Produces ~140 dB SNR
vs FFmpeg — only the last bit of IEEE 754 mantissa differs. Functionally
bitexact.

### Lossy codec output format

**FFmpeg**: Lossy codecs (MP3, AAC, Vorbis) typically output `fltp`
(float planar) format.

**Wedeo**: All audio output is interleaved (packed). Symphonia decodes to
planar buffers internally, but `audio_buffer_to_frame()` interleaves them
into a single packed plane. This matches FFmpeg's behavior after
`aresample` or when the output format is explicitly set to packed.

## I/O Architecture

### Demuxer I/O ownership

**FFmpeg**: The demuxer borrows the I/O context (`AVIOContext`) — it never
owns it. The `AVFormatContext` manages the I/O lifecycle.

**Wedeo**: Symphonia's `FormatReader` owns its I/O source. We transfer
ownership via `BufferedIo::take_inner()`, replacing the inner `IoContext`
with a dead stub. After `read_header()`, the `BufferedIo` parameter to
`read_packet()` and `seek()` is ignored — all I/O goes through symphonia's
internal reader.

### Write buffering

**FFmpeg**: `AVIOContext` has unified read/write buffering with separate
read and write positions.

**Wedeo**: `BufferedIo` has independent `read_buf` and `write_buf`. Read
buffering is invalidated on seek/flush. Write buffering flushes on seek
or explicit `flush()` call. The two buffers are never active simultaneously
in practice (a given `BufferedIo` is used for either reading or writing).

## Probe and Registry

### Priority-based codec/format selection

**FFmpeg**: Uses a single flat list of codecs/formats. When multiple
implementations exist (e.g., internal vs external libopus), build-time
configuration controls which is linked.

**Wedeo**: Uses runtime priority-based selection. Multiple implementations
can coexist (e.g., native PCM at priority 100, symphonia PCM at priority
100). `find_decoder()` picks the highest priority; `probe()` uses priority
as a tie-breaker when probe scores are equal.

### Probe score values

**FFmpeg**: WAV probe returns `AVPROBE_SCORE_MAX - 1` (99) for RIFF+WAVE,
`AVPROBE_SCORE_MAX` (100) for RF64/BW64.

**Wedeo**: Same scores. The symphonia WAV demuxer replicates FFmpeg's exact
probe scoring including the ACT demuxer conflict avoidance.

## Timestamp Handling

### Negative timestamps

**FFmpeg**: Timestamps can be negative. `int64_t` is used throughout.
`NOPTS_VALUE` is `INT64_MIN`.

**Wedeo**: Same convention (`i64`, `NOPTS_VALUE = i64::MIN`). However,
when passing timestamps to symphonia, we cast `i64` to `u64` which wraps
negative values. This could cause issues for files with negative DTS, but
is safe for typical audio files.

## Exp-Golomb Overflow Behavior

### Signed exp-Golomb at extreme ue values

**FFmpeg**: `get_se_golomb_long` computes `((buf >> 1) ^ sign) + 1` where
the `+ 1` overflows `int` for ue = 0xFFFFFFFF. C signed overflow is UB,
but FFmpeg relies on wrapping (compiled with `-fwrapv`).

**Wedeo**: Same formula in `get_se_golomb`. In Rust debug mode, the `+ 1`
would panic on i32 overflow. In release mode it wraps. This is unreachable
in practice — H.264 syntax elements constrain ue to ~100,000 max.

**Impact**: None for valid bitstreams. Debug-mode decode of a deliberately
corrupted stream could panic instead of producing garbage.

## H.264 Decoder

### Bitexact status

50/51 progressive CAVLC conformance files are BITEXACT (98%). Only
FM1_FT_E (FMO, out of scope) remains.

### CAVLC level decoding

**FFmpeg**: Uses pre-computed `cavlc_level_tab` lookup tables for fast level
decoding. Small levels (fitting in a 16-bit peek) take a direct lookup path;
large levels fall back to prefix/suffix parsing.

**Wedeo**: Uses direct prefix/suffix parsing for all levels (no lookup table
acceleration). Produces identical coefficient values to FFmpeg for all tested
content.

**Impact**: None for single-slice files (bitexact verified). Multi-slice files
may still have a subtle desync — under investigation.

### Dequantization approach

**FFmpeg**: Pre-computes a dequantization table:
`dequant4_coeff[list][qp][pos] = init[qp%6][class(pos)] * scalingMatrix[pos] << (qp/6 + 2)`.
This embeds a 64x normalization factor that is compensated by the IDCT's `>>6`.
The dequantized coefficient stored as `int16_t` overflows for typical QP values.
FFmpeg's C template code (`h264idct_template.c`) has this overflow — verified
by compiling a standalone C test that reproduces wrong pixel values from the
overflow. FFmpeg works in practice because the dequant normalization is fused
inline in `decode_residual` as `(level * qmul + 32) >> 6`, producing smaller
intermediate values that fit in int16.

**Wedeo**: Uses `dequant_4x4_flat()` which applies the spec-equivalent formula
without the intermediate 64x factor:
`level * DEQUANT4_COEFF_INIT[qp%6][pos_class] << (qp/6)`.
For the default flat-16 scaling matrix (Baseline/Main profile), this produces
identical final pixel values because `scalingMatrix=16` cancels with the
normalization: `16 * 2^(-4) = 1`. The DC Hadamard paths output i32 values
to avoid overflow, which are either fed through the IDCT (for blocks with AC)
or applied directly to pixels with `(dc + 32) >> 6` rounding (for DC-only blocks).

**Impact**: Bitexact. Non-default scaling matrices (High profile) will require
a per-position flat dequant variant.

### H.264 raw bitstream demuxer AU grouping

**FFmpeg**: The H.264 raw demuxer (`h264dec.c`) uses a full H.264 parser
(`h264_parser.c`) to detect access unit boundaries, tracking frame_num,
pic_order_cnt, and field_pic_flag changes.

**Wedeo**: Uses a simplified AU boundary detection: AUD NALs, SPS/PPS/SEI NALs
before slices, and `first_mb_in_slice == 0` (detected by checking if the first
exp-golomb bit is '1'). This is correct for conformance test files but may
mis-group NALs in streams with unusual NAL ordering.

**Impact**: Works correctly for FATE test files. May need parser-based grouping
for real-world streams.

### framecrc video decode mode

**FFmpeg**: The framecrc muxer checksums either raw packet data (`-c copy`) or
decoded frame data (when transcoding). For video conformance tests, FFmpeg
decodes the video and checksums the raw YUV output.

**Wedeo**: The framecrc tool auto-detects video streams and uses decode mode
(matching FFmpeg's decode behavior). Audio streams use packet passthrough mode
(matching FFmpeg's `-c copy`). The output format matches FFmpeg's header lines
(`#codec_id 0: rawvideo`, `#dimensions 0: WxH`, `#sar 0: N/D`).

## Adler-32 Checksum

**FFmpeg**: Initializes Adler-32 with `s1=0, s2=0` (non-standard, differs
from RFC 1950's `s1=1`).

**Wedeo**: Matches FFmpeg's non-standard init using
`adler2::Adler32::from_checksum(0)` in the framecrc tool. The standard
Adler-32 (`adler2::Adler32::new()`) is used elsewhere.

## H.264 Spec Deviations (verified, deliberate)

These are places where the implementation deliberately follows FFmpeg's behavior
rather than the literal spec text. Verified via full spec compliance audit.

### Output reordering uses FFmpeg's delayed_pics algorithm

**Spec (C.4)**: DPB bumping process — output the picture with smallest
PicOrderCnt when the DPB is full.

**Wedeo/FFmpeg**: Uses a separate `delayed_pics` buffer with dynamically
computed reorder depth based on `last_pocs` heuristic. Non-reference pictures
skip DPB storage entirely and are routed directly through `delayed_pics`.

**Impact**: None for conforming bitstreams. The heuristic matches FFmpeg's
output order exactly (goal is FFmpeg parity, not spec-literal HRD conformance).

### Block indexing uses raster-scan instead of z-scan

**Spec**: 4x4 sub-block indices use z-scan (zigzag within each 8x8 partition):
0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15.

**Wedeo/FFmpeg**: Uses raster-scan (row-major) internally. All lookups,
neighbor context, and colocated MV storage use raster indices consistently,
so the mapping is correct end-to-end.

### PPS `more_rbsp_data` uses FFmpeg heuristic

**Spec**: `more_rbsp_data()` checks for trailing RBSP bits.

**Wedeo/FFmpeg**: For profiles 66, 77, 88 with constraint_set flags set,
high-profile PPS extensions are not parsed regardless of remaining data.

### MMCO-5 MaxLongTermFrameIdx not tracked separately

**Spec (8.2.5.4.5)**: MMCO-5 sets MaxLongTermFrameIdx to "no long-term
frame indices", preventing subsequent MMCO-6 from assigning long-term indices.

**Wedeo**: Does not track MaxLongTermFrameIdx as a separate variable. MMCO-5
clears all long-term refs, but a subsequent MMCO-6 in the same MMCO command
sequence could assign a long-term index without the spec's guard check.

**Impact**: None for conforming bitstreams (the encoder must send MMCO-4 to
re-enable long-term indices after MMCO-5).

### DPB emergency eviction uses raw frame_num

**Spec (8.2.5.3)**: Sliding window removes the short-term ref with smallest
FrameNumWrap (which accounts for wrap-around).

**Wedeo**: The main `sliding_window_mark` path uses FrameNumWrap correctly.
The emergency fallback `Dpb::remove_oldest_short_term` (used only for
`fill_frame_num_gap` and DPB overflow) uses raw `frame_num` instead of
FrameNumWrap. For gap fill, frame_nums are sequential within one wrap cycle
so the comparison is equivalent.

### CAVLC level_prefix upper bound

**Spec (Table 9-6 note)**: level_prefix should not exceed 15 for
Baseline/Main profiles.

**Wedeo**: Allows level_prefix up to 28, handling the extended suffix
computation for High profile 10-bit content. More permissive than the
spec's Baseline/Main conformance constraint, but correct for all profiles.

### Spatial direct directZeroPredictionFlag

**Spec (8.4.1.2.2)**: Tracks `directZeroPredictionFlag` as an explicit
variable that controls MV suppression when colZeroFlag is set.

**Wedeo**: Does not track the flag as a named variable. The equivalent
behavior (set both refs to 0 and zero-out MVs when both neighbor refs
are unavailable) is implemented inline in the spatial direct code path.

## WavPack lossless audio

The native CLI reads and writes standalone WavPack and Matroska WavPack tracks.
For example, `wedeo ffmpeg -i input.wav -c:a wavpack output.wv` encodes the
audio. Use `-c copy` to carry the existing compressed signal into Matroska.
The codec adapter uses OxideAV. File and stdin decode, stdout stream copy and
encoder output from mono through the tested surround layouts are covered in
`scripts/check_wavpack.py`. The check uses an independent FFmpeg decoder with
sample and extension CRC checks enabled. Integer PCM through 32 bits and IEEE
binary32 are covered. The coded blocks carry their custom sample rate so
independent decoders can start at a later block.

DSD and paired hybrid correction files (.wvc) are outside this lossless path.

## QuickTime IMA4 audio

Wedeo decodes mono and stereo IMA4 in AIFF-C, fixed-packet CAF and QuickTime
MOV. It can encode signed PCM or copy existing IMA4 packets to a seekable
AIFF-C or MOV file. For example:

```sh
wedeo ffmpeg -i input.caf -c:a pcm_s16le decoded.wav
wedeo ffmpeg -i input.wav -c:a adpcm_ima_qt recording.aifc
wedeo ffmpeg -i recording.aifc -c copy recording.mov
```

Each 34-byte channel block produces 64 samples. AIFF-C exposes the complete
last block, including padding when the input ends between boundaries. MOV can
express the shorter presentation with an edit list. Wedeo keeps coded packet
duration and presentation duration separately for this case. The movie clock
uses the common denominator of the track time bases, with FFmpeg 9.1's minimum
and overflow fallback of 1,000 ticks per second.

The runtime gate in `scripts/check_ima4.py` compares complete AIFF-C encodes,
MOV sample clocks and actual decoded audio against the pinned FFmpeg build.
It includes raw packet copies, CAF priming across block boundaries, short
endings, seekable and streamed inputs, and invalid step indices. CAF output is exercised separately in `scripts/check_alac.py`. Fragmented
IMA4 MOV and arbitrary multisegment edits remain outside this gate.

## Dolby Digital (AC-3)

The native CLI reads base AC-3 from standalone files or stdin, Matroska, and
MP4/MOV. For decoded PCM and packet-preserving container changes:

```sh
wedeo ffmpeg -i soundtrack.ac3 -c:a pcm_f32le decoded.wav
wedeo ffmpeg -i soundtrack.ac3 -c copy presentation.mp4
wedeo ffmpeg -i presentation.mp4 -c copy restored.ac3
```

The decoder emits native-rate planar binary32 in speaker order, checks both
syncframe CRC regions, and drains overlap state through each coded frame.
OxideAV provides the bitstream information parser, bit reader, decoder state,
tables, CRC and inverse transforms. The base audio block implementation adapts
its private stages for FFmpeg-compatible dither, coupling, dequantization,
windowing and strict error handling. The source attribution and MIT license
are in the adapter. No external media executable is invoked by Wedeo.

The process gate compares full sample arrays, speaker-specific signals, clocks
and packet payloads across three sample rates and seven channel layouts. It
also covers swapped 16-bit word order, input pipes, seeking, the start and tail
of a container edit, a corrupt CRC and a truncated final frame. Standalone
packet copy preserves the source byte order. MOV and Matroska output use
canonical syncframe byte order. E-AC-3 and exhaustive AC-3 syntax coverage remain open.

Wedeo can also encode PCM with `-c:a ac3`. It negotiates a base AC-3 rate,
uses the standard per-layout default bitrate if one is omitted, and carries
the 256-sample analysis delay into the output container. To encode a stereo
file at 192 kb/s:

```sh
wedeo ffmpeg -i stereo.wav -c:a ac3 -b:a 192k soundtrack.ac3
```

The native encoder uses RustDCT and shares the decoder's bit allocation and
window. It budgets mantissas against the actual syncframe size, including
44.1 kHz frame-size alternation. Its selected tools include grouping and reuse
of exponents and stereo rematrixing. FFmpeg's high-frequency channel coupling
is an outstanding quality difference. `scripts/check_ac3_encode.py` measures
the source-to-decoded SNR separately for each speaker and compares clocks,
padding and decoder-reported sample counts through EOS. Native readback of
an encoder-authored MOV, MP4 or Matroska file retains the source sample count
on the tested boundary cases. On very short single-packet files FFmpeg 9.1 can
decode fewer or more samples from either encoder: for example, a one-sample
source presents zero samples in MOV and 1,280 in Matroska. Raw AC-3 always
contains complete 1,536-sample syncframes. Encoded bitstreams
from the two encoders can differ.

For a regular MOV audio edit, the AAC decoder accounts for both coded preroll
and any preceding empty edits. The multitrack regression re-encodes two AAC
tracks with distinct starts, copies the original AVC packets, and reopens the
AC-3 presentation. It compares both track timelines and all packet clocks
against FFmpeg. Arbitrary playlists of multiple nonempty edits remain open.

## Lossless FLAC encoding, packet copy and verification

The generic CLI encodes FLAC to standalone files, Matroska and MP4/MOV. It
accepts file or stdin input and supports standalone FLAC on stdout. For example:

```sh
wedeo ffmpeg -i source.wav -c:a flac archive.flac
wedeo ffmpeg -i archive.flac -c copy presentation.mp4
wedeo inspect presentation.mp4 --decoded-proof --json
```

The native `transcode --audio flac` command retains 24- and 32-bit source PCM.
The FFmpeg interface defaults to a maximum of 24 bits as FFmpeg 9.1 does.
Use `-sample_fmt s32 -strict experimental -bits_per_raw_sample 32` to keep a
full-width integer master through that interface. Precision and explicit frame
size can be selected per output stream. Automatic block sizing follows the
first filtered frame and limits the uncompressed payload to 128 KiB so a
subsequent raw FLAC stream copy remains readable. Floating-point audio is
quantized to integer PCM. The 16- and 24-bit encoding path uses flacenc, as in the file-fed
presentation helper. Full-width encoding uses signed 64-bit predictor
arithmetic, Rice residuals, and constant/verbatim alternatives. Stereo side
channels wider than 32 bits on input use the OxideAV decoder.

Seekable outputs receive final STREAMINFO with the actual sample count and
PCM MD5. A forward-only output may leave these fields unknown. MP4 carries
STREAMINFO in a dfLa metadata block, and Matroska carries a FLAC header in its
codec-private data. The muxers retain a terminal syncframe even when its
duration rounds below one Matroska tick.

The opt-in decoded proof reports actual pictures or sample frames per track,
full-width integer PCM SHA-256, and the number of successful FLAC footer
checks. It drains through EOF. The packet listing limit affects report
formatting. See `scripts/check_flac.py` for independent waveform, checksum,
packet-copy, metadata, speaker-layout and stream/EOF checks.

## FLAC in Ogg

The native Ogg writer supports FLAC, Opus and Vorbis logical streams in the same file. The `.oga` extension selects FLAC; `.ogg` retains its Vorbis default. Ogg FLAC uses one identification page, one metadata block per header packet and one unchanged FLAC frame per audio packet. The page-backed reader retains packet start offsets across continued pages. It applies explicit FLAC speaker-mask comments; the reference FFprobe can report its count-based FLAC layout while also displaying the mask tag. [Ogg mapping in RFC 9639](https://www.rfc-editor.org/rfc/rfc9639.html#section-10.1)

A seekable writer finalizes the STREAMINFO count, frame-size extrema and available PCM MD5, including the Ogg header-page CRC. On a pipe the count and MD5 are left unknown and the last granule is written at EOS. `inspect --decoded-proof` reads the actual packets and checks their FLAC footer CRCs. Comments, application metadata and pictures can survive packet copy; old positional seek tables and padding are omitted. The global comment dictionary and per-output-stream metadata follow FFmpeg's merge order. Partial in-frame FLAC edits require encoding to preserve the requested samples in Ogg. The runtime gate exercises both decoders and the actual file and pipe interfaces. [Regression commands](scripts/check_ogg_flac.py)

## Ogg, Opus and Vorbis output

The CLI encodes native Opus with `opus1` and Vorbis with `vorbis-enc`.
The Ogg muxer uses the Rust `ogg` crate for packet lacing and page checksums.
The decoder uses Symphonia for mono/stereo Vorbis and `rusty_vorbis` for
coupled multichannel Vorbis. Examples with explicit and inferred codecs:

```sh
wedeo ffmpeg -i source.wav -c:a libopus -b:a 96k voice.opus
wedeo ffmpeg -i source.wav -c:a libvorbis -q:a 4 music.ogg
wedeo ffmpeg -i tracks.mka -c copy -f ogg pipe:1 > tracks.ogg
```

Opus presentation clocks run at 48 kHz even for an 8 kHz encoder input.
Ogg granules, MP4 edits and Matroska CodecDelay/DiscardPadding describe
the trimmed presentation. Vorbis timing depends on the overlap between
successive packet block sizes. Wedeo gives newly encoded Vorbis a separate
preroll page and preserves original Ogg page endpoints during a copy.
The reference implementations are FFmpeg n9.1's `libopusenc.c`,
`vorbis_parser.c`, `oggparsevorbis.c` and `oggenc.c`.

Classic MP4 also carries Vorbis in an `mp4a` entry with ES descriptor object type `0xDD`, as registered by FFmpeg. Wedeo reads the Vorbis identification and setup headers, writes a matching sample entry, and uses the overlap between coded blocks to retain end padding and priming on remux. Xiph-laced and legacy 16-bit-length header packings are accepted. The runtime gate checks an independently authored 16 kHz recording and Wedeo-authored mono, stereo and surround files. Fragmented stdout output can retain extra terminal samples. On the measured 16,037-sample source, both FFmpeg and Wedeo fragment outputs decoded to 16,256 sample frames. Classic file output retained all 16,037 exactly in length.

The runtime gate checks full PCM readback through both decoders, multitrack
payloads, language, pipes, clocks and tail samples. It compares samples
decoded from the same lossy packets. Source-to-encoded quality and speed
depend on the encoder and material. Mapping families 0, 1 and discrete 255
are implemented for Opus. Ambisonic mappings remain outside this coverage.

Wedeo reads sequential, single-track FLAC, Opus and Vorbis Ogg links from files or pipes. Each link uses its own codec configuration, comments and trim. The checked links retain their codec, sample rate, speaker layout and FLAC precision. Ogg packet copy preserves the boundaries and comments of audio-bearing and header-only links. An empty link ends with a zero-lace EOS page and contributes zero packets and zero decoded samples. A packet-copy trim that would discard a replacement link’s initialization is rejected. To put the complete presentation in another container, decode and encode the audio. For example, `wedeo ffmpeg -i joined.ogg -c:a pcm_s32le master.mka` preserves the decoded FLAC precision. [Chained Ogg runtime regression](scripts/check_ogg_chains.py)

Playback joins independently decoded links. On the two-link Vorbis fixture this produces 23,800 sample frames, while FFmpeg 9.1 decoding the whole chain produces 24,184. On the Opus fixture both produce 72,168 sample frames and the waveforms differ. FFprobe packet timestamps can return to a link-local clock after a new serial. For seekable chains its displayed duration can describe only the final link or be unknown. Use decoded sample counts for the length of the presentation.

A 299-sample, single-packet Opus Matroska file carries both 312 samples of
encoder delay and 349 samples of tail discard. Wedeo recovers all 299 samples.
FFmpeg n9.1 exposes 648 samples on that fixture from either writer. Both
readers recover 299 from the corresponding Ogg presentation. A headers-only
Opus Ogg input yields zero native samples and EOF during FFmpeg probing.

## MPEG Audio Layer II

`wedeo ffmpeg -i input.wav -c:a mp2 -b:a 192k output.mp2` accepts the
six MPEG-1/MPEG-2 Layer II rates, mono or stereo, and each version's indexed
bitrates. Elementary output supports file and stdout. Matroska carries the
481-sample analysis delay and final discard padding. The streaming encoder
uses OxideAV's analysis filterbank, scalefactors, quantizer tables and
codeword writer. Wedeo allocates bits against the actual scalefactor costs
following FFmpeg's native MP2 encoder. Samples from the two lossy encoders
can differ. The decoder uses rusty_mp3’s Layer II float synthesis for all
supported rates and channel modes. Float output retains peaks beyond unity
for downstream gain processing. Protected frames verify the CRC-16 over
the last two header bytes, bit allocation and scalefactor selection.

Raw Layer II includes complete 1,152-sample coded frames. For Matroska,
FFmpeg n9.1's last-frame rule can leave part of the input in the encoder's
filterbank. A 1,152-sample source presents 671 samples on both readers from
either writer. A 1,153-sample source presents all 1,153. When a single
Matroska packet needs both start and end trimming, FFmpeg exposes 671
samples even from a one-sample source. Wedeo applies both trims and
recovers that one sample. Expecting identical source and decoded lengths
for every possible MP2 cut would conceal these behaviors.

`scripts/check_mp2.py` checks packet clocks, declared padding, independently
decoded PCM, speaker-specific signal error, full stream copy and pipes.
Elementary seeking primes the synthesis filter before returning a partial
packet. Free-format MPEG audio and MPEG multichannel extensions remain
outside the measured encoder contract.

## MPEG Audio Layer III

The native CLI encodes mono or stereo MP3 at the nine MPEG-1, MPEG-2 and
MPEG-2.5 sampling rates. The same encoder supplies raw MP3, Matroska, classic
MP4 and QuickTime MOV. Examples:

```sh
wedeo ffmpeg -i input.wav -c:a libmp3lame -b:a 128k output.mp3
wedeo ffmpeg -i input.wav -c:a mp3 -q:a 3 output.mka
wedeo ffmpeg -i input.wav -c:a libmp3lame -abr 1 -b:a 101k output.mp3
wedeo ffmpeg -i input.mp3 -c copy output.mp4
```

The `libmp3lame` CLI spelling selects Wedeo's Rust encoder. The analysis,
quantization, Huffman coding and bit-reservoir assembly come from
`rusty_mp3`. Wedeo bounds reservoir assembly to eight frames and drains
the coded analysis window at EOF. MPEG-TS and unindexed pipes expose every
flush frame. Indexed outputs retain the playback trim, including a fully
discarded final frame. The reservoir operates on MPEG-1 CBR
through 256 kb/s. VBR, ABR, MPEG-2/2.5 and 320 kb/s use independent access
units. ABR accepts a mean between legal MPEG bitrate indices. Each frame
uses the table for its MPEG version and its actual coded size feeds back
into the next bit budget. Silence can use the lowest legal index. An explicit
quality setting takes priority over ABR. With no explicit bitrate, the
encoder keeps its default rate. The CLI supports per-output-stream rate
options and the MPEG copyright and original bits. Perceptual equivalence to
LAME remains unqualified.

MP3 decoding uses the frame and reservoir decoder in `rusty_mp3` after
demuxing. Floating-point output retains synthesis peaks beyond +/-1. A gain
filter can attenuate those peaks before conversion to integer PCM. Protected
frames verify their header and side-information CRC-16. Missing reservoir
preroll is recorded in stream health and fails strict verification.

A seekable MP3 output receives an Info/Xing frame with the actual coded
length, seek table, delay, padding and checksums. Forward-only output, or
`-write_xing 0`, carries the complete coded windows. ID3 text metadata
supports `-id3v2_version 3`, `4` or `0`. An unindexed stream has no exact
gapless duration. The native reader consumes its last physical access unit
even when a bitrate-based size estimate rounds down.

MP4's MPEG audio object type can describe both Layer II and Layer III.
Wedeo reads the first indexed access unit to determine the actual layer,
sampling rate and speaker count. The Matroska and MOV adapters retain
encoder delay and tail padding across copies. Some MP4 edit lists place
whole packets outside the audible interval; FFmpeg can omit those packets
from its default report. Compare physical payloads with `-ignore_editlist 1`
and check the normal decoded presentation separately.

On a 48 kHz, one-sample MP3 Matroska encode, FFmpeg n9.1 presents 47 samples
from either writer. Wedeo applies both trims and returns one. On the tested
reference-authored low-rate MP3 files, FFmpeg n9.1's own raw output can
present 529 more samples than its Matroska output. Wedeo carries the full
encoder and decoder delay in its file tag. The process gate checks signal
per channel, CBR packet sizes and clocks, container round trips, and tagged
and unindexed file or pipe output. See `scripts/check_mp3.py`.

## Enhanced AC-3

The native `eac3` encoder writes independent Dolby Digital Plus syncframes
to elementary files, stdout and Matroska. It shares the AC-3 analysis
filterbank, bit allocation and quantizers. Annex E has a distinct syncframe
header, frame-level exponent strategies, block syntax and CRC. An example:

```sh
wedeo ffmpeg -i soundtrack.wav -c:a eac3 -b:a 448k presentation.mka
wedeo ffmpeg -i presentation.mka -c copy restored.eac3
```

The encoder chooses one, two, three or six 256-sample blocks following the
bitrate and sample-rate limits in FFmpeg's `ac3enc.c`. It carries the
256-sample analysis delay, drains through EOF and budgets mantissas against
the actual byte count of each frame. It supports the three full sampling
rates and the AC-3 speaker layouts through 5.1. Standard independent-stream
decoding uses the OxideAV Annex E BSI and frame parsers, with Wedeo's shared
AC-3 dither, exponent reconstruction, coupling and float synthesis.
`scripts/check_eac3.py` compares both encoders with independent full
decoders and verifies packet clocks, integer rounding boundaries and CRC.

Classic MP4 and QuickTime MOV use `ec-3` sample entries with `dec3`
configuration. Fractional syncframes form six-block physical samples; a
partial final group is retained. When remuxing Matroska, Wedeo takes each
group's coded duration from its headers before applying the final edit.
Copying back to elementary E-AC-3 retains every physical syncframe.

An independent substream and its dependent substreams share one clock.
Wedeo applies each dependent channel map to named speaker positions.
On the synthetic 7.1 fixture, the 5.1 base contains 1103 Hz and 1240 Hz
side speakers and the dependent substream adds an 829 Hz and 966 Hz rear
pair. FFmpeg n9.1's combined decode produced digital silence at side-left
and a duplicate of rear-left at side-right. Native readback kept all eight
tones after raw, Matroska, MP4 and MOV copies. A one-sample independent
input has a separate reference difference: both writers produce identical
packet clocks, but FFmpeg can expose extra PCM when start and tail trimming
affect the same syncframe. Wedeo applies both edits.

## Audio cuts and single-input filters

On a decode/encode path, input-side `-ss` and `-t` cut before the audio
filterchain; output-side `-ss`, `-to` and `-t` select samples after the
filters and negotiated output conversion. Wedeo slices PCM planes at exact
sample indices. It retains the previous block's ending sample clock when
that sample rounds to the next Matroska timestamp, preserving real gaps and
avoiding duplicate or missing samples at millisecond boundaries. A stream
copy still obeys compressed packet boundaries.

```sh
wedeo ffmpeg -i input.flac -ss 0.017 -t 0.023 -c:a pcm_s16le excerpt.wav
wedeo ffmpeg -i input.wav -af 'volume=-6dB,afade=t=in:d=0.25' output.wav
wedeo ffmpeg -i input.wav -af 'adelay=25|50,apad=pad_len=77' delayed.wav
```

Single-input audio chains support constant gain in float, double and
fixed precision, sample- or timestamp-based `atrim`, shaped `afade`,
per-channel `adelay`, finite `apad`, `anull` and `asetpts=PTS-STARTPTS`.
A bare `apad` can use an explicit output time limit. Padding drains one
chunk at a time. Unknown simple filters and filtering with explicit audio
stream copy return errors. Arbitrary evaluation expressions and multiple filtered outputs remain open.

## Explicit soundtrack selection

`-map 0:a:1` selects the second audio track of the first input. Positive
maps append output tracks in command order, including duplicates. Negative
maps remove matching tracks from the current list. Absolute stream indices,
media-type-relative indices, metadata matches and optional maps are
resolved against the opened inputs. A missing required match fails.
WAV output requires exactly one audio track. Without an explicit map it
prefers the default soundtrack, then the one with the most channels. Other
containers can retain Wedeo's existing preserve-all behavior.

## Labelled audio graphs

The FFmpeg interface can sequence and mix multiple file-fed audio tracks and
one standard input. Each branch uses Wedeo's demuxer, decoder, resampler and
simple audio filters. Concatenation reads the active segment; mixing buffers
enough decoded samples to form an output block. Input streams can have
different sample rates, layouts or block sizes.

```sh
wedeo ffmpeg -i first.wav -i second.flac -filter_complex '[0:a][1:a]concat=n=2:v=0:a=1[out]' -map '[out]' sequence.wav
wedeo ffmpeg -i first.wav -i second.wav -filter_complex '[1:a]adelay=237S:all=1[b];[0:a][b]amix=inputs=2:normalize=0[out]' -map '[out]' mix.wav
```

`amix` supports weights, normalization, dropout transition and the three
FFmpeg duration modes. A nonzero dropout transition updates its gain per
output block; the available FIFO lengths at EOF can affect samples during
that transition. `dropout_transition=0` requests immediate renormalization.
A graph can emit one filtered soundtrack alongside mapped video or other
audio. Mapped file streams keep their requested output order. Multi-input
requests for encoding use the normal decoder and encoder path. For example,
the following preserves the original video and soundtrack and adds an edit:

```sh
wedeo ffmpeg -i movie.mp4 -i voice.wav -filter_complex '[0:a][1:a]amix=normalize=0[edit]' -map 0:v -map 0:a -map '[edit]' -c copy -c:a:1 flac with-edit.mp4
```

`amerge` routes channels to named speaker positions and stops at the shortest
input. `acrossfade` supports successive clips, shortened overlap for short
middle segments, independent fade-in/out curves and non-overlap fades.
`afade` and `acrossfade` use the same sample-domain curve functions as the
FFmpeg reference. The runtime gate checks actual compressed video packet
clocks and hashes, channel order, and complete decoded PCM.

## AAC in LOAS/LATM

`wedeo ffmpeg -f loas -i pipe:0 -f s16le pipe:1` decodes a file-fed broadcast transport stream incrementally. `wedeo ffmpeg -i source.m4a -c:a copy -f latm output.loas` wraps AAC access units. Copying a LOAS input to MP4 retains the coded AAC bytes with their sample clock. Raw LOAS has no MP4 edit list, so decoding an extracted stream can include encoder priming and tail padding.

The reader uses the existing rusty_aac LATM parser for a single synchronously framed program, layer and subframe. It accepts configurations with inferred or explicit ASC length and variable or fixed access-unit length. A configuration change requiring a new audio track is rejected. The file format carries an 11-bit sync word and a 13-bit length. The writer checks that limit after adding the transport header fields and payload-length bytes.

For fresh framing the default `-smc-interval 20` inserts a StreamMuxConfig on the first and every twentieth subsequent frame. The supported range is 1–65,535. A compatible LOAS-to-LOAS packet copy can retain the original framing, including ancillary data, configuration cadence and LD/ELD frames. Fresh LD/ELD framing is unsupported. The reference muxer also rejects these object types. FFprobe reports the physical LOAS packets on its 1/28,224,000 clock. A short file can have no reported timestamps while its decoded PCM still has a known length. [Runtime acceptance](scripts/check_latm.py)

## Audio and H.264 in MPEG transport streams

Wedeo reads 188-byte TS, 192-byte M2TS and 204-byte transport packets. Program tables supply audio PIDs and language tags. ADTS and LOAS/LATM use the existing AAC readers. For input that labels ADTS as LATM, the decoder uses the actual framing and FFprobe retains the PMT codec tag. H.264 pictures can accompany the audio. The TS reader converts Annex B to the packet format used by the native decoder and MP4 writer.

`wedeo ffmpeg -f mpegts -i pipe:0 -map 0:a:0 -f s16le pipe:1` extracts PCM. `wedeo ffmpeg -i broadcast.ts -map 0 -c copy recording.mp4` preserves the supported sound and picture tracks. Classic MP4 accounts for video decoder preroll and the first picture’s presentation time in its edit list. Fragmented MP4 shifts all tracks onto the same nonnegative decode clock, preserving the A/V offset across fragments. MPEG-TS FFprobe duration estimates can end at the final PES timestamp plus one access-unit duration. Actual decoded samples can extend beyond that estimate. Audio seeks on files replay from the beginning to recover the codec overlap and noise state before returning the requested suffix.

The native reader and variable-bitrate 188-byte TS writer support AAC, MPEG audio layers II and III, AC-3, E-AC-3 (including dependent channels), and H.264. For example, `wedeo ffmpeg -i input.mp4 -map 0 -c copy -f mpegts pipe:1` streams a transport with ADTS audio. Add `-mpegts_flags latm` for LOAS/LATM audio. Wedeo reframes ADTS input for that option. FFmpeg can retain the original ADTS bytes under a LATM program tag. MPEG-TS exposes coded priming and padding that an MP4 edit may hide.

Output programs can use explicit stream PIDs, titles, languages and PCR intervals. The default service provider is Wedeo. Each program table must fit one PSI section. Constant mux rates and 192-byte M2TS output are unsupported. DVB AC-3 uses the registration and basic AC-3 descriptors. A changing elementary configuration or damaged packet can stop decoding. [Read regression](scripts/check_mpegts_audio.py) · [Write regression](scripts/check_mpegts_write.py)

## MPEG Layer II/III and fragmented MP4

`wedeo ffmpeg -i source.mp4 -c copy -movflags +empty_moov+frag_keyframe -f mp4 pipe:1` preserves MPEG audio frames. Wedeo applies the finite MP4 edit through the final frame, including fully discarded MP3 postroll. For a complete single soundtrack with a validated sample index, Wedeo also writes the priming, padding and presentation counts into the initialization segment. It verifies the declared sample count and clock when draining the last fragment. Other tracks share the presentation shift to the precision of their time bases.

FFmpeg 9.1 reads the MPEG audio remainder but only initializes the leading skip automatically for AAC in an empty-moov file. `ffmpeg -ss 0 -i fragment.mp4 -f s16le output.pcm` also applies the declared MPEG audio skip on tested regular-grid copies. For consumers that require ordinary FFmpeg playback, `wedeo ffmpeg -i source.mp4 -c copy -movflags +faststart -f mp4 pipe:1` writes a classic front-loaded index. That layout buffers the media before emitting the full movie. Multiple independent tracks and irregular audible final-frame clocks are ineligible for the shared iTunes declaration. [Runtime regression](scripts/check_mpeg_audio_fragments.py)

### Choosing fragment boundaries

`-frag_duration` uses microseconds, `-frag_size` uses compressed payload bytes,
and `-min_frag_duration` sets the minimum elapsed time before a cut. Either
maximum selects fragmented output on files and pipes. `-movflags +frag_every_frame`
cuts at each packet subject to the minimum duration. A duration cut uses the
current track's decode clock. A byte cut includes the incoming packet size.
For example, `-movflags +empty_moov -frag_duration 100000 -f mp4 pipe:1`
requests an empty initial sample table and 100 ms fragments.

With an explicit fragmentation method and no empty- or delayed-moov flag,
the first media block is indexed in the initial movie header. Subsequent
blocks carry fragment indexes. With `+delay_moov` the initial fragment waits
for every mapped track or EOS. Native builds spill large fragment payloads to
temporary storage. The WebAssembly backend uses memory-backed storage. The
default automatic byte boundary remains 1 MiB. Numeric limits support decimal,
hexadecimal and common SI/binary magnitude suffixes. General FFmpeg arithmetic
expressions remain outside the parser. [Runtime checks](scripts/check_fragment_cadence.py)

### Fresh fragmented audio encodes

A fresh fragmented encode carries the encoder’s priming and actual terminal discard. The writer emits `ftyp` immediately, then writes the initialization segment when the first media fragment is ready. File and stdin sources use the same bounded fragment buffer. A complete encode that fits in this buffer can declare its exact presentation at EOS. For unchanged-rate, unfiltered PCM with a known byte extent, the encoder can also declare the full extent before emitting a longer stream. Wedeo checks the emitted coded count and terminal padding against that declaration.

For a longer raw pipe with unknown length, an open media edit and the final sample durations preserve exact native PCM. Copying that stream to `+faststart` closes its edit using the completed index. Use faststart for ordinary FFmpeg playback when the source length is unknown. FFmpeg 9.1 reads the known-length AAC declaration directly and applies declared Layer II/III priming on a zero seek. The native reader honors the edits directly. [Runtime checks](scripts/check_mpeg_audio_fragments.py)

AC-3, E-AC-3, Opus and Vorbis also preserve native decoded presentation. E-AC-3 uses the block count of each conversion group, including a short final group. Opus packet durations come from their TOC at the MP4 clock of 48 kHz. Vorbis uses the overlap of adjacent transform windows. A tagged fragment validates each variable packet window against its trun duration as well as checking the complete track at EOS. Vorbis can determine the final padding after observing the encoded windows; a long live Vorbis output uses an open edit. A faststart copy closes that edit for independent playback. Default FFmpeg empty-moov playback can still expose Dolby priming. [Runtime checks](scripts/check_mpeg_audio_fragments.py)

## Edited AAC and fragmented MP4

For a complete contiguous AAC copy with a bounded normal-rate edit, Wedeo checks the access-unit index in decoded-sample units. This includes HE-AAC when its core and output sample rates differ. When there is one soundtrack and the clock can be normalized, the fragmented writer preserves every coded packet, writes the complete coded durations, and signals exact priming, presented samples and end padding using a movie edit and the standard iTunes freeform gapless tag. A copied picture track receives the same presentation shift to the precision of its timebase. The first packet and first audible sample can therefore have different timestamps than the original; their spacing and A/V synchronization are preserved. An explicitly retained absolute clock takes precedence. Independent soundtracks do not share gapless counts.

The native reader applies the finite out-point on fragmented input, including older Wedeo output without the tag. Strict drain rejects a missing complete fragment or inconsistent sample clock when a gapless declaration describes a complete track. Packet-only inspection of untagged fragments follows the reference reader's fragment behavior. FFmpeg 9.1 disables its advanced edit-list path for empty-moov input, but honors the remainder in the iTunes tag. FFmpeg 7.1.5 on the test host retained terminal padding even on the original classic source.

The default file output is classic faststart and default pipe output is fragmented. Explicit `-movflags +empty_moov+frag_keyframe` selects fragmented output even for a file. `-movflags +faststart` selects a complete front-loaded sample index even for stdout. The latter emits the sample table and media at finalization. The native classic writer spools media payloads above 8 MiB to an anonymous temporary file; its index remains in memory. WebAssembly retains the in-memory buffer. [Runtime acceptance](scripts/check_fragmented_aac.py)
