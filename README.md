# Wedeo

Wedeo is a Rust media toolkit that lets you look inside a video file, decode its frames, and change how its audio and video are packaged. The same H.264 and VP9 decoders run in the command-line tool and in a browser through WebAssembly.

![Wedeo decoding the bundled MP4 in Firefox, with video, audio, and container information visible](web/studio.png)

[Open the studio](https://wedeo.sharifhsn.dev/) · [Download the standalone studio](https://wedeo.sharifhsn.dev/downloads/Wedeo.zip)

## Clip a multitrack recording

[Open the multitrack clipper](https://wedeo.sharifhsn.dev/?clip). The demo has a low tone on Audio 1 and a high tone on Audio 2. Play the recording and switch tracks to audition them. Choose **2.000 s** for In and **12.000 s** for Out, then export a ten-second Matroska file with both tracks. The clipper copies encoded packets at keyframe boundaries. Browser video playback depends on the input container and codec. The clipper keeps the compressed file in memory. For audio preview it seeks up to one second before the in-point, decodes through the selection, and retains one planar float sample per channel for each selected sample time. A ten-second, 48 kHz mono selection retains 1.92 MB of PCM. The decoder and Web Audio transfer use temporary buffers; switching tracks or marks releases the previous preview.

## Try the command line

Run Wedeo directly from [PyPI](https://pypi.org/project/wedeo/) with [uv](https://docs.astral.sh/uv/). Start with a familiar FFmpeg command. This one changes the container from MP4 to Matroska and copies the encoded tracks:

```sh
uvx wedeo ffmpeg -i input.mp4 -c copy output.mkv
uvx wedeo ffprobe -show_streams -of json output.mkv
```

For transformations, choose whichever spelling you prefer. These commands both convert a WAV file to 16 kHz mono:

```sh
uvx wedeo ffmpeg -i input.wav -ar 16000 -ac 1 ffmpeg-style.wav
uvx wedeo transcode -i input.wav --sample-rate 16000 --channels 1 -o native-style.wav
```

Use `uvx wedeo --help` to explore the native commands or `uvx wedeo studio` to open the browser studio. The FFmpeg interface supports a subset of FFmpeg options. The prebuilt wheel runs on x86-64 Linux with glibc 2.39 or later. Source installs require Rust and NASM.

### What happens to the second audio track?

In a two-second test clip with one H.264 video track and two distinct AAC audio tracks, FFmpeg 7.1.5 selected one video and one audio track for `-c copy`. Wedeo 0.3.1 copied all three to Matroska. FFmpeg also copied all three with `-map 0 -c copy`. We compared the SHA-256 of every encoded packet in stream order: 48 video packets and 95 packets per audio track. This example checks track selection and payloads; timestamps and container metadata have separate semantics.

To reproduce from this checkout with FFmpeg, FFprobe, Python 3, and uv installed, run `python3 scripts/check_multitrack_remux.py`. [User report](https://ffmpeg.org/pipermail/ffmpeg-user/2012-May/006470.html) · [FFmpeg stream selection](https://ffmpeg.org/ffmpeg.html#Automatic-stream-selection)

## Run the studio locally

With Rust installed through rustup, run these commands from the repository root. The build uses the toolchain pinned in `rust-toolchain.toml`. Python 3 serves the demo locally.

```sh
rustup target add wasm32-unknown-unknown
./web/build.sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory web
```

Open [the local studio](http://127.0.0.1:8000/). It starts with a two-second H.264 clip. Click **Step +1** to see the next decoded frame, play its audio, or inspect the MP4 box tree. You can also drop in a file of your own. The browser processes it locally.

## Inside the project

- [Codecs](codecs) and [containers](formats) implement H.264, VP9, PCM, MP4, Matroska, IVF, and WAV. [Adapters](adapters) provide AV1 encoding and decoding and additional audio decoders. The optional rav1d decoder uses a dav1d-compatible FFI boundary and assembly optimizations.
- [The Rust library](crates/wedeo/README.md) exposes typed audio and video readers. Its feature flags support an audio-only build.
- [The wgpu backend](crates/wedeo-gpu-wgpu) can run scaling and color conversion on a GPU. Build the CLI with `--features gpu-wgpu` and pass `--gpu` to a transcode that requests scaling. The CLI reports the selected adapter or why it fell back to the CPU.
- [The test harness](tests/wedeo-oracle) compares selected decoder output with a pinned FFmpeg revision. [Known differences](DIVERGENCES.md) describe where behavior varies.

[Roadmap](ROADMAP.md) · [Architecture](docs/ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md) · [Historical development notes](docs/history) · [LGPL-2.1-or-later license](LICENSE)

## File-fed Firefox presentation

Build `cargo build --release --locked -p wedeo-presentation`. The local CLI
`wedeo-presentation video-only.mp4 program.wav new.mp4` copies the H.264
access units with Wedeo's native MP4 reader/writer and encodes the WAV as
lossless FLAC in-process. The WAV provides the complete program timeline,
including intentional silence. One FLAC sample tick is one PCM sample frame.
The first audio sample is at zero, with zero encoder priming and no end padding.

Input is one H.264 track with contiguous 24 fps timestamps starting at zero,
equal PTS/DTS, and no edit list. The WAV must be s16le, mono or stereo, 8–48 kHz,
and match the video duration exactly. Limits are 120 seconds, 128 MiB for
video input and 24 MiB for WAV input. The native faststart mux buffers packet
payloads in memory. Output must be a new file. Firefox 153 on Linux recognized
both tracks in the 16 kHz test and its offline audio decoder reproduced the
entire WAV. Other player and platform support for FLAC-in-MP4 varies.

For packetized FLAC audio, `wedeo inspect --verify FILE.mp4` checks each
encoded frame's CRC-16 before counting the decoded block. A footer mismatch
exits nonzero with its track, timestamp, file position when known, and stored
and calculated CRCs. Strict decoding also rejects the frame. Resilient
decoding records a corrupt packet in stream health and skips the affected
audio block. A decoded-sample comparison and a frame CRC check test different
properties; both are useful for a lossless presentation.
On success the inspect JSON field `verified_flac_frame_crcs` counts only
successful encoded-frame CRC checks, summed over the FLAC tracks. It is zero
without verification or when there are no FLAC frames. `--max-packets` limits
the packet listing, not the number of checks. A strict CRC failure exits
nonzero and does not emit a success report.

### Single-pass decoded-track proof

`wedeo inspect --decoded-proof INPUT.mp4` enables strict decoding and JSON
output. It adds a `decoded_tracks` array, one row per declared track, keyed
by numeric `id`. Inspect without this flag omits the array and performs no
PCM hashing. A strict decode or FLAC footer error exits nonzero.

For a row with `status: "decoded"`, `video_pictures` counts actual emitted
pictures. On audio rows, `audio_sample_frames` counts samples per channel;
`sample_format`, `sample_rate`, and `channels` come from emitted audio
blocks. `pcm_sha256` hashes the complete stream of active integer samples in
frame order, channel-interleaved, little-endian, with no header, padding,
resampling or precision conversion. `canonical_format` is `u8`, `s16le`,
`s32le` or `s64le`. The FLAC decoder emits s32; all 32 bits are hashed.
A shape/rate/format change within one track fails the proof. Each FLAC row
reports its own `verified_flac_frame_crcs`; the existing top-level field
remains the total.

Check the exit status, verified flag, clean health, complete expected track
set and every expected row's status. An unopened decoder, missing decoder,
unsupported track kind, empty output or floating-point output has an explicit
status (`decoder_open_failed`, `no_decoder`, `unsupported_media_type`,
`no_output`, `unsupported_sample_format`). Such rows have no usable integer
PCM digest. Counts include decoder output at end of stream. `--max-packets`
limits listed packets only. The proof holds incremental counters and hash
state per track and does not retain decoded samples or pictures.
