# Enhanced AC-3 fixture

`eac3_71_tones.eac3` is synthetic. It contains nine independent 5.1 syncframes, each followed by a dependent frame carrying the rear L/R pair. The signal has 13,000 48 kHz source samples per channel. `scripts/check_aac_encode.py` generates the source with `signal(13000, 48000, 8, 3)`. In WAVE order, the tones are 281, 418, 555, 61, 829, 966, 1103 and 1240 Hz. The deterministic noise source is seeded by that function.

To regenerate, supply those little-endian S16 samples to OxideAV AC-3 0.0.11's `eac3::encoder::make_encoder` at 768,000 bits/s. Map WAV channels to the encoder's L,C,R,Ls,Rs,LFE,Lb,Rb order with `[0,2,1,6,7,3,4,5]`. Submit chunks of 179 sample frames, drain after each push, then flush and concatenate the access units. The regression compares every recovered packet and every native decoded float sample after each file-fed container transfer.
