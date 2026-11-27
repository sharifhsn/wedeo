//! AC-3 dithering in the zero-seed mode used by FFmpeg's float decoder.
#[derive(Clone)]
pub(super) struct Dither {
    history: [u32; 64],
    cursor: usize,
}
impl Default for Dither {
    fn default() -> Self {
        // av_lfg_init(0) expands its seed using MD5 in groups of four words.
        Self {
            cursor: 0,
            history: [
                0, 0, 0, 0, 0, 0, 0, 0, 993487710, 4117489507, 3416434684, 2538713799, 1528817306,
                2248869295, 723931338, 2460581808, 1930815723, 2338490275, 769382579, 487165090,
                1785050232, 3383897524, 2520251343, 3561126196, 3012616885, 2460503346, 554741894,
                631838767, 596809201, 3338159863, 1549482577, 3869751860, 3596186405, 2771903455,
                3414222132, 3941397212, 2612751313, 782810385, 2349256288, 1750707997, 4049204814,
                3256073478, 710768517, 3860978772, 3100351118, 3869544952, 2245517093, 2440927982,
                2975253779, 1540958685, 4138326705, 3287047978, 1377116941, 3803609047, 1881028327,
                1409671879, 3721083618, 2511890154, 514931866, 879118018, 2342815014, 3005606335,
                703626569, 3381055288,
            ],
        }
    }
}
impl Dither {
    pub(super) fn next(&mut self) -> f32 {
        let i = self.cursor;
        let value = self.history[i.wrapping_sub(24) & 63]
            .wrapping_add(self.history[i.wrapping_sub(55) & 63]);
        self.history[i & 63] = value;
        self.cursor = i.wrapping_add(1);
        let mantissa = (((value >> 8) * 181) >> 8) as i32 - 5931008;
        mantissa as f32 / 8388608.0
    }
}
