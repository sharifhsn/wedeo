# Wedeo's AAC dependency

This directory contains the library sources of upstream rusty_aac 2.3.0, published from commit `d4757c57d40f627004749d29f116f00b724b9f45`. The crates.io archive SHA-256 is `4acb2ed3ca485ac7d9e141756f5d9a010ab351635a99ab49980f9e411c5686ed`. The standalone manifest retains the library target and features. [Upstream](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/tree/d4757c57d40f627004749d29f116f00b724b9f45/crates/rusty_aac) · [License](LICENSE)

Wedeo added a per-decoder overlap setting in `src/decode/mod.rs` and `src/decode/synth.rs`. Normal library callers retain upstream ISO synthesis. The FFmpeg interface selects FFmpeg's short overlap for an irregular transition between AAC windows. This applies to the general audio filterbank. Upstream encoder sources are identical to the published archive. On dependency updates compare both decoding modes against the joined AAC input in Wedeo's runtime suite.
