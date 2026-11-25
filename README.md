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

## Short raw PCM clips

Build the audio-only executable with `cargo build --release -p wedeo-audio-ops --bin wedeo-pcm`.
`wedeo-pcm RATE CHANNELS [FILE|-]` reads a complete headerless signed 16-bit
little-endian clip from a file or stdin and writes headerless mono 16 kHz s16le
to stdout. Input accepts one or two interleaved channels, integer rates from
8,000 to 96,000 Hz, and one frame through 12 seconds. Close stdin to signal
end of input. Invalid or oversized input exits nonzero before any output.
A valid clip shorter than the resampling filter startup window can yield zero
samples. The Rust entry point is `wedeo_audio_ops::pcm16k::convert`.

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

## Render a local film

Build `cargo build --release --locked -p wedeo-film`. Pipe tightly packed RGB24
or 8-bit planar YUV420P into the executable, then close stdin. For example,
`wedeo-film rgb24 1280 720 802 new-film.mp4 < frames.rgb` produces one 24 fps
H.264 Constrained Baseline track. RGB input carries nonlinear BT.709 component
values, YUV input uses BT.709 limited range. Use even dimensions from 16×16
through 1920×1080. The encoder accepts 1–14,400 frames and retains at most
128 MiB of compressed payload for the native faststart MP4 muxer. It rejects
truncated or surplus input and preserves existing output files.

For held images use `wedeo-film rgb24-repeat WIDTH HEIGHT FRAME_COUNT NEW.mp4`.
Write a four-byte **little-endian unsigned count** followed by one complete
`WIDTH * HEIGHT * 3` RGB24 image per consecutive run. A count of 1 presents
the image once. The counts must sum to FRAME_COUNT and stdin must end there.
Zero, overrun, incomplete records and trailing data fail before publication.
Each run converts its image to YUV once, then submits those pixels once per
presentation frame. No H.264 access unit is duplicated.

For an ordered PNG sequence, `python3 tools/wedeo-storyboard.py plan.json
new-film.mp4 --encoder target/release/wedeo-film` uses Pillow for image loading,
crop, aspect-preserving fit, padding, and text. The Rust producer encodes and
muxes the resulting frames. Each clip selects a half-open range of its listed
files and repeats each selected picture for `hold` frames. Clips run in list order.
PNG paths are relative to the plan. A relative font path is resolved against the
PNG's directory. A private X11 reader can supply packed RGB bytes directly.

```json
{"width":1280,"height":720,"clips":[
  {"files":["title.png"],"hold":48},
  {"files":["a.png","b.png","c.png"],"start":1,"end":3,"hold":12,
   "crop":[10,10,200,120],"pad":"black",
   "text":{"value":"Station 72","font":"/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf","size":32,"xy":[24,24]}}
]}
```
