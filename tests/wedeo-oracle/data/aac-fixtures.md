# AAC decoder regression inputs

These small fixtures contain generated signals. CI only needs the Wedeo CLI
and the pinned FFmpeg decoder to reopen them. FFmpeg n9.1's native AAC encoder
produces LC, so encoding on every CI run would miss the other decoding paths.

| File | Origin and purpose |
| --- | --- |
| aac_main_prediction.aac | First 16 frames of FFmpeg 7.1.5 Main, mono, 48 kHz, 64 kb/s, twoloop, bitexact. Input comes from the first channel of the stereo render of web/samples/chord_48k.wav. Ten frames use Main prediction across 87 signalled bands. |
| aac_ltp_prediction.aac | The same chord and encoder settings in LTP. Three long-window frames of this short prefix have LTP enabled with lag 1024, coefficient index zero and the first twelve bands predicted. The independent FFmpeg decoder changes by up to 7,948 signed-16 units with those bands enabled. |
| aac_he.m4a, aac_hev2.m4a | FDK AAC 2.0.3 via fdkaac 1.0.6, profiles 5 and 29. Two distinct tone mixtures, 12,345 stereo input frames at 48 kHz, ISO gapless edits. The 24 kHz presentation clock rounds to 12,346 decoded frames. |
| aac_ld.m4a, aac_eld.m4a | Same source and encoder, profiles 23 and 39 at 64 kb/s. Both present exactly 12,345 frames. |
| aac_he_crc.aac | Profile 5 ADTS with a protected header and non-default buffer fullness from the same input. |
| aac_lc_crc_four.aac | First two complete FDK AAC 2.0.3 ADTS transport frames from 48 kHz mono AAC-LC at 64 kb/s with protection and four subframes. The input was 32,037 signed samples of a sine wave, amplitude 14,000 and phase increment 0.15 radians per sample. Each frame has a header CRC, three block positions and four block CRCs. |
| aac_he_mono.m4a | Profile 5, 40 kb/s, single-channel 48 kHz input with tones at 285 and 7,641 Hz. Its mono core and SBR extension produce a 16,060-frame stereo presentation in FFmpeg. |

The file aac_he_no_ps.m4a carries the same coded packets as aac_he_mono.m4a.
Its AudioSpecificConfig adds sync extension 0x548 with psPresentFlag set to
zero, changing the presentation to one channel. Both sources have 16,060 frames.

For the four stereo M4A inputs, left frequencies are 391, 6,111 and 13,917 Hz.
Right frequencies are 501, 7,374 and 13,178 Hz. The signed-16 amplitudes are
9,000, 3,100 and 2,100 respectively. Each channel starts at phase zero, with
the sum rounded to the nearest integer at each sample. Use fdkaac options
`-S --no-timestamp -G 1 -p PROFILE -b RATE`, with 32,000 bits/s for profile
29 and 64,000 for the others. The protected ADTS input also uses `-f 2 -C`.
The presentation regression uses FFmpeg to remux the coded packets into its
other containers and independently decode both implementations’ files.
