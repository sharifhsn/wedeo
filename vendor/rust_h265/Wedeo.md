Wedeo uses the published rust_h265 0.4.1 source, crate SHA-256 `673f6ab280648836c8a4b2bdaf4877532b2715e3fdcf6e37a2f46ebed41c8cfd` and upstream commit `f582ce89d110491b159a093c82a27400a0ce08e0`. Upstream offers MIT or Apache-2.0. Both licenses are included.

The local API addition carries optional caller-owned metadata from the first slice to its reconstructed frame, through the ordinary and threaded display queues. Wedeo uses it for MP4/Matroska presentation timestamps and edit visibility. Untagged callers keep using decode_nal. Picture reconstruction and the reference decoder’s display decisions remain upstream. To compare the change, diff src/decoder.rs and src/output.rs against the published crate.

Wedeo also opts into capping a redundant PPS transform-skip threshold at the largest transform allowed by the active SPS. FFmpeg reads that threshold in libavcodec/hevc/ps.c and tests eligible transform sizes against it. Capping it preserves that comparison for every possible coded block. The original strict decoder option remains the upstream default. The legacy PERSIST_RPARAM_A_RExt_Sony_1 stream and the corrected third revision are checked against FFmpeg’s published checksums. This option changes src/pps.rs as well as src/decoder.rs.

Parameter-set compatibility. Keep the base and extended PPS interpretations when
an extension is present. Resolve them using the SPS actually named by the PPS,
including after parameter-set replacement. Main-profile PS_A_VIDYO_3 contains
an incomplete newer extension syntax. Wedeo consumes the validated base PPS
without reading past its RBSP. FFmpeg describes the same fixture in commit
56e3cd23d486d6aa2e3dcddc57c8048547df4f42.
