# Proof and FFmpeg comparison

From the Wedeo checkout on Aster:

```sh
python3 verification/run.py fast
python3 verification/run.py release
```

Both commands build the release CLI from source under the shared Cargo build lock and run pinned Verus with `--no-cheating`. Fast runs replay seven actual CLI cases plus one FFV1 archive. The local cache stores only FFmpeg raw reference outputs, keyed by verifier-independent oracle binary, command arguments, filenames and fixture content. The checker validates each cached result against the original RGBA frame sequence. Wedeo is executed every time. Release runs force fresh references, add 48 validation cases at four other rates, compare two archives, and compile a deliberately incorrect CLI in a temporary directory. Each result records the tested binary and source/proof hashes, source status, commands, frame indices and clock readback. A failure replaces the previous status. The default receipts live in `../evidence/verus-seek/{fast,release}.json`.

## First component: numbered-image input seeking

The target is the zero-origin image2 decoded-video path with a positive constant frame rate, nonnegative integer microsecond input `-ss`, optional output frame cap and an unchanged picture time base. Copy mode, timestamp offsets, output-side seeks, explicit duration windows and decoder reordering have separate semantics. The CLI path uses a backward integer seek for preroll and trims against a start rounded to nearest, with exact halves rounded up. It rebases the retained pictures to start at zero. For a rate of `num/den` pictures per second and seek `u` microseconds, the first retained source index is `floor((2*u*num + 1_000_000*den) / (2_000_000*den))`. Indices at/past EOF yield no pictures.

The [executable clock kernel](../bins/wedeo-cli/src/input_clock/image_sequence/clock.rs) is included verbatim by Cargo and by [the Verus proof](numbered-seek/proof.rs). The function contract covers intermediate arithmetic and i64 saturation. The composition theorem covers representable FFmpeg ticks, valid inputs indexed in presentation order, and a trim end at or beyond the sequence length. For any input index it proves membership, output ordinal and the length of the capped suffix, including the empty suffix. A second lemma establishes uniqueness and order. The negative control changes one comparison in a disposable copy of this same kernel and requires both a Verus postcondition violation and a real, incorrect one-frame CLI output.

The independent reference is FFmpeg `74e4393595cf2b5857f0da925c4e0dd74ea306e5`. See [input packet offset and accurate-seek setup](https://github.com/FFmpeg/FFmpeg/blob/74e4393595cf2b5857f0da925c4e0dd74ea306e5/fftools/ffmpeg_demux.c), [rational rescaling](https://github.com/FFmpeg/FFmpeg/blob/74e4393595cf2b5857f0da925c4e0dd74ea306e5/libavutil/mathematics.c), [video trim](https://github.com/FFmpeg/FFmpeg/blob/74e4393595cf2b5857f0da925c4e0dd74ea306e5/libavfilter/trim.c) and [image2 packet ordering](https://github.com/FFmpeg/FFmpeg/blob/74e4393595cf2b5857f0da925c4e0dd74ea306e5/libavformat/img2dec.c). The relation between that C and the mathematical spec was reviewed manually. The proofs cover the shared Rust arithmetic and selection contract. File I/O, argument parsing, frame enumeration, filter routing, the encoder, the final frame limit and muxer are exercised through actual binaries. The Verus frontend, vstd contracts, Z3, Rust compiler and target execution are trusted.

## Toolchain and extension

Paths can be set with `--verus`, `--rust`, `--ffmpeg`, `--target`, `--state` and `--build-lock`. Use the extracted [Verus Linux x86-64 release](https://github.com/verus-lang/verus/releases/tag/release%2F0.2026.11.29.f823b28), the Rust 1.100.0 distribution and the matching FFmpeg/ffprobe oracle pair built by the numbered-image checkpoint. [toolchain.json](toolchain.json) pins the distribution, verification driver, libraries, solver, and reference binaries. The runner uses the distribution's driver directly with the explicit Rust sysroot. On a different target, qualify and review the oracle/toolchain pins before using its results.

When adding a component, state its supported input domain and mathematical result, including the equality or tolerance expected. Put the executable body on the real CLI path, have Verus check that same body, then exercise an independently built FFmpeg through the public interface. Add a fault both checkers must detect. Keep proof-only edits separate from edits to executable code and theorem statements so an agent's fix to a failing proof can be reviewed against the original obligation. Refer to [the local and upstream reference guides](CONTEXT.md).

Use `python3 verification/run.py proof` for proof-only edits. The [formalization program](PROGRAM.md) defines the three calibration milestones and overall completion criteria. The project skill lives in [.agents/skills/wedeo-refinement/SKILL.md](../.agents/skills/wedeo-refinement/SKILL.md).
