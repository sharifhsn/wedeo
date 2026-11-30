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

In the source checkout, an input-side `-ss` starts decoding at the container's indexed packet. AAC and MP3 decoder history can affect the first samples after a seek. For an exact slice of the continuously decoded audio, use the native range command. This example extracts 150 ms starting at 400 ms:

```sh
target/debug/wedeo transcode -i soundtrack.mkv --from 0.4 --duration 0.15 --no-video --audio pcm_s16le -o cut.wav
```

For a seekable MPEG transport stream, the FFmpeg interface seeks to the PES packet containing the decoder preroll. This example cuts a 150 ms soundtrack from a recording:

```sh
target/debug/wedeo ffmpeg -ss 0.4 -i recording.ts -t 0.15 -map 0:a:0 -c:a pcm_s16le cut.wav
```

The source checkout also reads MPEG program streams and DVD-Video VOB files from a file or stdin. This exports the video as lossless FFV1 and decodes the first soundtrack to 32-bit PCM, retaining the low bits of 20- or 24-bit DVD LPCM:

```sh
wedeo ffmpeg -i recording.vob -map 0:v:0 -map 0:a:0 -c:v ffv1 -c:a pcm_s32le archive.mkv
```

For joined transport recordings, the FFmpeg interface corrects large timestamp jumps across the selected streams. Set `-dts_delta_threshold` in seconds to change the default 10-second threshold, or use `-copyts` to retain the recorded jumps.

When an AAC edit joins incompatible window lengths, `wedeo ffmpeg` reconstructs the join with the FFmpeg short window. The native `transcode` command applies each frame’s own window as specified by ISO AAC.

In the FFmpeg interface, `-an` before `-i` disables audio for that input. For example, `wedeo ffmpeg -an -i camera.mp4 -i narration.wav -map 0:v -map 1:a -c copy narrated.mov` copies the picture and replacement soundtrack. `-vn` follows the same input scoping for video.

For a very short Matroska soundtrack, encoder delay and end padding can refer to the same packet. The FFmpeg interface follows FFmpeg’s initial skip handling. To honor both container trims when extracting the authored samples, use `wedeo transcode -i short.mkv --audio pcm_f32le -o short.wav`.

Use `-frames:a N` (also `-aframes N`) after the input to bound an audio export. For example, `wedeo ffmpeg -i recording.aac -frames:a 5 -c:a copy excerpt.aac` copies five AAC packets. When encoding, the limit is checked as filtered blocks enter the encoder queue. The last block and encoder drain can produce additional coded packets. `-frames:a:0` selects the first output soundtrack, and other mapped tracks stop at the limiting track’s end time.

Use `-shortest` to end a multi-track output when the first selected stream finishes. For example, `wedeo ffmpeg -i camera.mp4 -i narration.wav -map 0:v -map 1:a -c copy -shortest narrated.mov` keeps complete packets through that boundary. Encoded streams drain before the muxer closes. `-shortest_buf_duration` sets the synchronization buffer in seconds and defaults to 10.

For a frame-limited AAC export with `-movflags +empty_moov`, the initialization segment is written before the first encoded packet and the default timeline exposes encoder priming. Use `+delay_moov` to write the initial timing edit after packet timestamps are known. For a frame-limited Vorbis export, the last Ogg page carries the encoder’s end granule, including any requested timestamp offset.

When copying compressed audio from TS on stdin, input-side `-ss` can retain preceding packets in the output. Place `-ss` after `-i pipe:0` for output-side packet selection.

The source checkout also supports piped input for transcoding. To decode a
streamed Ogg Opus file, run either command after building the CLI:

```sh
target/debug/wedeo ffmpeg -i pipe:0 -c:a pcm_s16le decoded.wav < voice.ogg
target/debug/wedeo transcode -i - --no-video --audio pcm_s16le -o decoded.wav < voice.ogg
```

To send AU audio through stdout from the source build:

```sh
target/debug/wedeo ffmpeg -i voice.wav -c:a pcm_mulaw -f au pipe:1 > voice.au
```

Use `uvx wedeo --help` to explore the native commands or `uvx wedeo studio` to open the browser studio. The FFmpeg interface supports a subset of FFmpeg options. The prebuilt wheel runs on x86-64 Linux with glibc 2.39 or later. Source installs require Rust and NASM.

### Declare the speakers in a PCM file

A WAV file can carry 16 channels without identifying every speaker. When you know
the input order is 9.1.6, declare it before `-i` to preserve the positions in AAC:

```sh
wedeo ffmpeg -ch_layout 9.1.6 -i speakers.wav -c:a aac speakers.mp4
```

After `-i`, the same option selects the output layout. For example,
`-ch_layout stereo -c:a pcm_s16le` downmixes to stereo.
`wedeo ffmpeg -layouts` lists the names and interleaved order.

### Write a lossless Ogg soundtrack

The source-built CLI uses FLAC by default for `.oga`. You can also select the codec and container explicitly:

```sh
wedeo ffmpeg -i input.wav -c:a flac -f ogg recording.oga
wedeo ffmpeg -i recording.oga -c:a copy archive.flac
wedeo inspect --decoded-proof --json recording.oga
```

For a full-width signed 32-bit master, include `-sample_fmt s32 -strict experimental -bits_per_raw_sample 32` when encoding through the FFmpeg interface. Use `-metadata:s:a:0 language=eng` to label the first output soundtrack.

### Inspect audio packets

The source-built CLI can report each encoded packet from one soundtrack. This prints the first five timestamps, durations, byte sizes and SHA-256 payload hashes as JSON.

```sh
wedeo ffprobe -select_streams a:0 -read_intervals '%+#5' \
  -show_entries packet=pts,dts,duration,size,data_hash -show_data_hash SHA256 -of json input.m4a
```

Use `-count_packets -show_entries stream=index,time_base,nb_read_packets` for a per-stream count. Packet hashes cover compressed or PCM payloads in the input container.

### Copy a soundtrack with MOV edits

A soundtrack can play several regions of the same stored audio, including the same region twice. The source-built CLI keeps those edits when copying a soundtrack to another MP4:

```sh
wedeo ffmpeg -i edited.mov -map 0:a:0 -c:a copy soundtrack.mp4
```

To export the samples in playback order instead, use `-c:a pcm_s16le soundtrack.wav`.

To recover samples stored outside an MP4 or MOV edit, put `-ignore_editlist 1` before the affected input. This also exposes material omitted by intentional cuts, including encoder preroll. The same option works with `wedeo ffprobe` to inspect stored packet clocks and payload hashes. For an ALAC soundtrack whose edit hides its final packet, write a new file that plays the recovered audio:

```sh
wedeo ffmpeg -ignore_editlist 1 -i edited.m4a -map 0:a:0 -c copy recovered.m4a
```


### Select AAC quality

The source-built CLI varies the AAC bitrate with the audio. A higher
`-q:a` requests finer encoding. This example writes an AAC-LC M4A.

```sh
wedeo ffmpeg -i input.wav -c:a aac -q:a 2 output.m4a
```

For an average bitrate over the recording, give AAC a bitrate and select
`abr`. The encoder uses more bits on demanding passages.

```sh
wedeo ffmpeg -i input.wav -c:a aac -b:a 160k -aac_rc abr output.m4a
```

### Convert headerless PCM

This reads 22,050 Hz stereo signed 16-bit little-endian samples from stdin and writes 16 kHz mono samples to stdout.

```sh
wedeo ffmpeg -f s16le -ar 22050 -ac 2 -i pipe:0 -ar 16000 -ac 1 -f s16le pipe:1 < stereo.raw > mono.raw
```

Use a file path in place of either pipe. Each input takes its own format, rate and channel options before `-i`. Raw output carries only interleaved sample bytes. Use `-c:a copy` with matching input and output formats to preserve the coded bytes.

### Produce two soundtracks from one pipe

The source-built CLI can decode a WAV from stdin once and send the same samples to two filters.
This writes the original level to the first FLAC track and a quieter version to the second.

```sh
wedeo ffmpeg -i pipe:0 -filter_complex '[0:a]asplit[dry][x];[x]volume=0.5[quiet]' \
  -map '[dry]' -map '[quiet]' -c:a flac levels.mkv < input.wav
```

For a 32-bit integer master, the native command keeps all signed sample bits.

```sh
wedeo transcode -i master.wav --audio flac -o archive.flac
```

The source-built FFmpeg interface follows FFmpeg’s 24-bit default for a 32-bit
input. To request all 32 bits, use `-c:a flac -sample_fmt s32 -strict experimental -bits_per_raw_sample 32`.

### Convert still images and encode VP8 or VP9

```sh
wedeo ffmpeg -i animation.gif -c:v ffv1 animation.mkv
wedeo ffmpeg -i movie.mp4 -an -c:v libvpx -crf 12 -g 48 movie.webm
wedeo ffmpeg -i source-10bit.mkv -an -c:v libvpx-vp9 -crf 24 -b:v 0 -g 48 deep.webm
wedeo frame-image --to tiff texture.webp > texture.tiff
wedeo frame-image --to rgba8 texture.tiff > texture.rgba
wedeo frame-image --to png pipe:0 < texture-16bit.pam > texture-16bit.png
wedeo frame-image --to rgba64le texture-16bit.png > texture.rgba64le
wedeo ffmpeg -i recording.webm -an -c:v vp9 lossless.mkv
wedeo inspect --verify --picture-hash --json lossless.mkv
```

`frame-image` reads the first oriented picture from a file or stdin. It recognizes BMP, GIF, JPEG, PNG, TIFF, WebP and Netpbm images. PNG, TIFF and PAM exports retain 16-bit integer samples, including partial alpha. A grayscale-plus-alpha TIFF export uses RGBA to preserve both channels. For raw output choose `rgba8` or `rgba64le`. Both write tightly packed top-down pixels to stdout and a JSON shape and stride to stderr. JPEG drops alpha and GIF quantizes colors. The existing `frame-rgba8` command preserves stored PNG row order and its strict single-picture contract. For animated GIF input, `wedeo ffmpeg` decodes one pass through all pictures with their individual delays. Use FFV1 in Matroska for a lossless movie with transparency, or `-pix_fmt bgra -f rawvideo pipe:1` for tightly packed full-frame canvases. Input seeks replay the preceding pictures to reconstruct the requested canvas.

The VP8 encoder writes single-pass, constant-quality 8-bit YUV420P video. `-crf` accepts 0 through 63 and `-g` sets the maximum keyframe interval. Target bitrate and lookahead are outside this mode.

VP9 defaults to lossless 8-bit YUV420P. Pass a positive `-crf` or `-lossless 0` for lossy VP9. That path preserves planar 4:2:0, 4:2:2 and 4:4:4 at 8, 10 and 12 bits and chooses the corresponding VP9 profile. `-g` sets the keyframe interval. Positive target bitrates are unsupported. Native VP8 decoding keeps hidden reference pictures out of the displayed frame count. The CLI also decodes 10- and 12-bit VP9 in IVF and WebM. The decoder preserves the native 4:2:0, 4:2:2 or 4:4:4 samples through end of stream on files and stdin.

`--picture-hash` requests the decoded proof and adds `picture_sha256` to each decoded video track. It hashes native visible rows in frame, plane and row order through EOS, excluding padding. The ordinary decoded proof still omits video hashing.

### Read or export an AVIF still

```sh
wedeo ffmpeg -i photo.heic -frames:v 1 -c:v librav1e -qp 40 photo.avif
wedeo frame-image --to png photo.avif > photo.png
wedeo ffmpeg -i photo.avif -c:v copy preserved.mp4
wedeo ffmpeg -i sequence.ivf -frames:v 1 -c:v copy -f avif pipe:1 > first.avif
```

Direct AVIF and HEIC input accepts contiguous coded image items from files and stdin, including multiple images, clean apertures, mirroring and quarter-turn rotations. The default image is the primary item. Select another with `-map 0:v:1`. The still AVIF writer accepts one independent AV1 color picture and an optional matching monochrome alpha picture. Compressed copy preserves the coded samples. Fresh encoding uses rav1e with 8-, 10- or 12-bit planar samples. A lower `-qp` within 1–255 requests higher quality. For a pair of stored color and alpha streams, map both to preserve transparency during copy:

```sh
wedeo ffmpeg -i transparent.avif -map 0:v:0 -map 0:v:1 -c:v copy preserved.avif
wedeo frame-image --to rgba8 tiled.avif > image.rgba
wedeo ffprobe -show_entries stream_group=index,id,type,nb_streams:stream_group_components -of json tiled.avif
```

The default display path assembles tile grids, clips the edge tiles to the visible image and merges a linked straight-alpha component. `-map 0:g:0` selects the first group's physical member streams. Explicit video mappings retain the original 10- or 12-bit component precision. FFmpeg's alpha filter combines 8-bit components for display. Animation and premultiplied auxiliary-alpha composition remain open.

### Resize a video

```sh
wedeo ffmpeg -i input.mkv -vf "scale=w=640:h=-2:flags=lanczos" -c:v ffv1 smaller.mkv
wedeo ffmpeg -i input.mkv -vf "scale=640:360:force_original_aspect_ratio=decrease:force_divisible_by=2" -c:v ffv1 bounded.mkv
wedeo transcode -i input.mkv --size 640x360 --video ffv1 -o resized.mkv
```

The CPU scaler filters planar YUV and gray samples at native precision. It supports point (`neighbor`), bilinear, bicubic, Lanczos, area, Gaussian, sinc, spline, bicublin and experimental kernels. To select the output sample format, use `-pix_fmt` or follow the scale filter with `format=yuv420p`. The scale filter preserves display aspect ratio by adjusting sample aspect ratio. Use `reset_sar=1` for square pixels.

### Crop, flip, rotate and pad

```sh
wedeo ffmpeg -i input.mkv -vf "crop=iw/2:ih/2,hflip,transpose=clock" -c:v ffv1 edited.mkv
wedeo ffmpeg -i input.mkv -vf "crop=w=320:h=240:x=mod(n*2\\,iw-ow+1):y=(ih-oh)/2" -c:v ffv1 panning.mkv
```

Crop width and height are evaluated against each input geometry. Its offsets can follow the displayed frame number `n` or presentation time in seconds `t`. Subsampled formats align the rectangle to the chroma grid by default. Use `exact=1` to request the given luma coordinates. Transpose accepts `clock`, `cclock`, `clock_flip` and `cclock_flip` and the optional `passthrough=portrait` or `passthrough=landscape`. Each operation runs in filter order, including when combined with `scale` and `format`.

To add a centered border, use negative offsets. Set the sample aspect ratio with `setsar` or the display aspect ratio with `setdar`. These two filters change the aspect metadata while keeping the stored pixels and dimensions.

```sh
wedeo ffmpeg -i input.mkv -vf "pad=iw+32:ih+32:-1:-1:color=DarkSeaGreen,setsar=1/1" -c:v ffv1 framed.mkv
```

### Pipe raw RGB, YUV and alpha planes

The raw video muxer writes tightly packed visible rows in frame order. The raw demuxer takes geometry, pixel layout and frame rate before the input. It accepts a file or stdin and rejects a partial final picture. A raw file carries no headers or timestamps of its own.

```sh
wedeo ffmpeg -i clip.mp4 -map 0:v:0 -frames:v 1 -pix_fmt rgb24 -f rawvideo frame.rgb
wedeo ffmpeg -f rawvideo -pixel_format rgba -video_size 640x360 -framerate 24 -i pipe:0 -vf "scale=320:180,format=yuva420p" -c:v ffv1 clip.mkv
wedeo ffprobe -f rawvideo -pixel_format rgb24 -video_size 640x360 -framerate 30000/1001 -show_packets -of json frames.rgb
```

The CPU scaler supports integer planar GBR and packed RGB24, BGR24, RGBA, BGRA, ARGB and ABGR at the RGB boundary. For example, use `scale=640:-2:out_color_matrix=bt709:out_range=tv` to convert RGB to limited-range BT.709 YUV. Use `in_color_matrix` to specify the YUV source matrix when converting to RGB.

### Read and write HEVC

```sh
wedeo ffprobe -show_streams -of json camera.mp4
wedeo inspect --verify --picture-hash --json camera.mp4
wedeo ffmpeg -i camera-main8.mp4 -an -c:v vp9 edit.mkv
wedeo ffmpeg -copyts -i camera-main422-10.mp4 -an -c:v ffv1 archive.mkv
```

MPEG-4 Part 2 Simple and Advanced Simple video in AVI, MP4 and Matroska can be decoded, exported and remuxed. Wedeo preserves the picture clock across B-frame reordering, including when stream-copying a Matroska input to MP4.

```sh
wedeo ffmpeg -i capture.avi -map 0:v:0 -map 0:a:0 -c copy edit.mkv
wedeo ffmpeg -copyts -i legacy.mkv -map 0:v:0 -c:v copy archive.mp4
wedeo ffmpeg -i legacy.mp4 -map 0:v:0 -c:v ffv1 lossless.mkv
```

AVI files use the RIFF/OpenDML index when available. Forward-only input parses the stream declarations and emits complete media chunks while the pipe is still open. MPEG-4 AVI stream copy to MOV/MP4 or Matroska separates packed DivX B-pictures and supplies their presentation timestamps. Uncompressed BGR input respects both DIB row order and padding. For tagged Annex B AVC and HEVC input, Wedeo can copy the NAL payloads into length-prefixed movie samples and recover their presentation clock from picture order.

Wedeo also writes ProRes editing masters with the Rust OxideAV encoder. MOV and Matroska support Proxy, LT, Standard, HQ, 4444 and 4444 XQ. Automatic profile selection chooses HQ for subsampled color and 4444 for full chroma or alpha.

```sh
wedeo ffmpeg -i source.mp4 -map 0:v:0 -c:v prores_ks -profile:v hq master.mov
wedeo ffmpeg -i overlay.mkv -c:v prores_ks -profile:v 4444xq -alpha_bits 16 overlay.mov
```

Use `-q:v` for a fixed quantizer or `-b:v` for a bitrate target with a known frame rate. The encoder accepts 1, 2, 4 or 8 macroblocks per slice, named quantization matrices, and 0-, 8- or 16-bit coded alpha. With `-flags +ildct` the encoder follows each source picture’s field parity. Use `-field_order tt` or `bb` to select the order explicitly.

The CLI decodes fixed-geometry, single-layer HEVC at 8, 10 and 12 bits in monochrome or with 4:2:0, 4:2:2 or 4:4:4 sampling. For a 10-bit monochrome source, `-pix_fmt gray10le -f rawvideo` emits its native grayscale samples. In MP4 and Matroska it uses the hvcC configuration and keeps packet timing attached to the picture through display reordering. A reference picture hidden by an MP4 edit can still contribute to later visible pictures. Raw Annex B input reads parameter sets from the stream and drains the decoder at EOF. FFV1 export preserves the native sample precision. Lossless VP9 export accepts 8-bit 4:2:0.

For HEVC output, 8-bit 4:2:0 uses low-delay P pictures between IDRs, with a default GOP of 48. Higher depths and 4:2:2 or 4:4:4 use intra pictures. The encoder accepts a fixed QP or a target video bitrate. Subsampled dimensions must align with the chroma grid. These examples use the local source CLI:

```sh
wedeo ffmpeg -i camera.mp4 -an -c:v hevc -g 24 -b:v 1M presentation.mp4
wedeo transcode -i master.mkv --no-audio --video hevc -o presentation.mkv
wedeo ffmpeg -i presentation.mp4 -map 0:v:0 -c:v copy -f hevc video.h265
```

### Check a lossless FFV1 archive

```sh
wedeo ffprobe -show_streams -of json archive.mkv
wedeo inspect --verify --picture-hash --json archive.mkv
wedeo ffmpeg -i archive.mkv -c copy preserved.mkv
wedeo ffmpeg -i camera.mp4 -an -c:v ffv1 lossless.mkv
```

The normal CLI recognizes both native FFV1 Matroska tracks and FFmpeg's Video-for-Windows FFV1 tracks. It decodes the original sample precision, carries codec state across inter pictures, and verifies FFV1 slice CRCs when present. Qualified cases include versions 1 and 3, multi-slice pictures and alpha. Stream copy preserves the coded video for an independent decoder. Encoding with `-c:v ffv1` writes a new version-3 stream with slice CRCs, inter pictures and a keyframe every twelve pictures. Output retains the selected native planar precision, including alpha on supported formats.

### Decode or repack a ProRes editing master

```sh
wedeo inspect --verify --picture-hash --json master.mov
wedeo ffmpeg -i master.mov -an -c:v ffv1 lossless.mkv
wedeo ffmpeg -i master.mov -c copy preserved.mkv
```

The CLI decodes the four ProRes 422 profiles and ProRes 4444 and XQ. It retains native precision and alpha and weaves field-coded pictures in display order. MOV and Matroska copies retain the ProRes profile tag. A QuickTime clean aperture is preserved on a container copy and applied to a picture transcode. Picture hashes describe the complete decoded sample planes before the container crop.

### Decode MPEG-1/2 video or copy a broadcast stream

```sh
wedeo inspect --verify --picture-hash --json recording.m2v
wedeo ffmpeg -copyts -i broadcast.ts -an -c:v ffv1 broadcast.mkv
wedeo ffmpeg -copyts -i broadcast.ts -map 0 -c copy -mpegts_copyts 1 -muxdelay 0 copy.ts
```

The CLI decodes MPEG-1 and MPEG-2 elementary streams, Matroska video tracks and MPEG transport streams. Reconstructed I/P/B pictures retain the timestamp associated with each coded picture, including when display order differs from packet order. The decoder supports 8-bit 4:2:0 and 4:2:2. Source streams with no clock retain unknown PTS. Program streams (`.mpg` or `.vob`) are a separate container.

### Make a movie from numbered images

```sh
wedeo ffmpeg -framerate 24000/1001 -start_number 57 -i 'shot%04d.png' -c:v ffv1 shots.mkv
wedeo ffmpeg -framerate 24 -i 'photo%03d.jpg' -c:v copy originals.mkv
wedeo ffprobe -framerate 24 -show_packets -of json 'photo%03d.jpg'
```

Each PNG or JPEG supplies one frame. Numbering starts at zero by default and the initial search checks five indices. Use `-start_number_range` to change the search window (up to 65,536). A pattern accepts one decimal field and `%%` for a literal percent sign. Use `-pattern_type none` for a literal filename. The first presented frame has timestamp zero regardless of the starting filename. Stream copy into Matroska preserves each compressed image. The PNG sequence decoder accepts single-picture PNGs through 8-bit precision. For 16-bit stills, use `frame-image`.

### Read a texture from a file

The source-built CLI accepts a PNG, JPEG, or the first decoded picture from a supported video file.

```sh
wedeo frame-rgb24 texture.png > texture.rgb 2> texture.json
```

On success, stdout contains exactly `width × height × 3` bytes. Start at the top left and read unsigned 8-bit red, green, blue triples across each row. The JSON object on stderr gives `width`, `height`, `stride` in bytes, and `pixel_format` (`rgb24`). Stills honor EXIF orientation and discard alpha without compositing. The output limit is 33,554,432 pixels. Check the exit status before consuming either stream.

For a static PNG texture with transparency, use the RGBA8 reader:

```sh
wedeo frame-rgba8 texture.png > texture.rgba 2> texture.json
wedeo inspect --verify --json texture.png
```

Each row contains `width × 4` bytes, in stored top-to-bottom order, with straight red, green, blue and alpha samples. RGB values under fully transparent pixels are preserved. The export also accepts `pipe:0`. It expands grayscale, palette and transparency values to RGBA8 and rejects animated or 16-bit PNGs. It applies no orientation or color-profile transform. The encoded-input limit is 256 MiB and the decoded limit is 33,554,432 pixels.

To encode a Juice transparent render, pass one P7 PAM with `DEPTH 4`, `MAXVAL 255`, and `TUPLTYPE RGB_ALPHA`. For raw top-down RGBA8, supply the dimensions. Both paths tag the PNG as sRGB and preserve every color and alpha byte, including RGB under fully transparent pixels.

```sh
wedeo frame-png render.pam > render.png
wedeo frame-png --rgba8 640x480 pipe:0 < render.rgba > render.png
wedeo frame-rgba8 render.png > recovered.rgba 2> dimensions.json
```

Both input modes accept a filename or stdin (`pipe:0` or `-`). The encoder reads one raster through EOF, rejects short or trailing data, and allows up to 33,554,432 pixels and an 8 KiB PAM header. Use Juice’s `--render-pam` output for this straight-alpha sRGB8 interface. Its scene-linear premultiplied float pass carries a different representation.

For a valid PNG, inspection reports `format_name: "png"`, `verified: true` and one decoded unit. Audio/video verification requires a clean drain and output from every declared audio/video track. Unsupported or empty tracks cannot produce a successful verification. With `--verify`, check the process exit code before accepting output. `--decoded-proof` alone returns a diagnostic report even when a track has no decoder or no output.

### What happens to the second audio track?

In a two-second test clip with one H.264 video track and two distinct AAC audio tracks, FFmpeg 7.1.5 selected one video and one audio track for `-c copy`. Wedeo 0.3.1 copied all three to Matroska. FFmpeg also copied all three with `-map 0 -c copy`. We compared the SHA-256 of every encoded packet in stream order: 48 video packets and 95 packets per audio track. This example checks track selection and payloads; timestamps and container metadata have separate semantics.

For an export that takes one soundtrack, such as WAV, FLAC or ADTS, Wedeo's FFmpeg interface chooses a default track within each input, then compares channel counts across inputs. An earlier input wins a tie. To choose the sound explicitly, use `-map 0:a:1`. To keep both soundtracks and make the second one the playback default, use:

```sh
wedeo ffmpeg -i source.mkv -map 0 -c copy -disposition:a:0 0 -disposition:a:1 default output.mp4
```

For Matroska inputs with competing soundtracks, `-analyzeduration` sets the per-stream discovery time in microseconds and `-probesize` sets the input packet-byte budget. Both belong before the corresponding `-i`. The defaults are five seconds and 5,000,000 bytes. A default soundtrack that first appears after discovery can be selected explicitly with `-map`.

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
