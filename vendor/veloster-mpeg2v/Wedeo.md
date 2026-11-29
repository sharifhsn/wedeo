# Wedeo MPEG video dependency

The starting source is the published `veloster-mpeg2v 0.1.10` crate (SHA-256 `3ae496d97b5501f2e039730b99e074573ca4c0b6cef5f863233f84503b6998d3`), upstream repository revision `ca40f5e26174bb6619508db199d5a091c444b855`, path `crates/mpeg2v`. The upstream manifest identifies Veloster Multimedia Contributors and offers MIT or Apache-2.0 licensing. The Apache-2.0 license is included here.

Wedeo replaces the private transform in `src/idct.rs` (now shared via `wedeo-video-ops::mpeg_idct`) with the fixed-point 8-bit simple IDCT from the FFmpeg 9.1 comparison. The replacement is LGPL-2.1-or-later. Keep all parsing, entropy decoding, prediction, display reordering and public APIs from the original crate. Wedeo's CLI tests compare reconstructed pictures through independent FFmpeg decoding, including long prediction chains where small transform rounding differences accumulate. When updating, repeat the comparison before retiring this patch.
