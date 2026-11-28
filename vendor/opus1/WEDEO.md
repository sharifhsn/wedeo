# Wedeo's Opus dependency

This is the library from the published opus1 0.3.0 archive, SHA-256 `8371789de09e00d6805166461224f024848c1fd155c6df28da8c19eebcc3650d`, upstream commit `13eee3ecfd9fc9b6932a4d10a72f1d24d0140627`. The private manifest retains the upstream library features. The source, license, compile-time documentation and optional model assets accompany the library. Wedeo enables `std` and `heap`. [Upstream](https://github.com/RealEffect/opus1/tree/13eee3ecfd9fc9b6932a4d10a72f1d24d0140627) · [License](COPYING)

The downstream change adds a per-decoder switch for the order in which CELT fills collapsed transient bands. In FFmpeg compatibility mode, a coupled stream consumes the shared random sequence channel by channel, using the existing Opus band reconstruction routine. Ordinary decoding retains libopus traversal. When upgrading, run the stereo and multistream regression in `scripts/check_ogg_audio.py` with the independent FFmpeg oracle.
