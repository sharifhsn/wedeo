//! Fixed-point MPEG video IDCT matching the normal FFmpeg n9.1 8-bit simple
//! transform. Reference: libavcodec/simple_idct_template.c, LGPL-2.1-or-later.
//! Adapted from the FFmpeg simple IDCT, copyright (c) 2001 Michael Niedermayer.
//! The row reduction preserves the signed 16-bit intermediate used by FFmpeg.

fn axis(input: [i32; 8], round: i64, shift: u32) -> [i32; 8] {
    const W1: i64 = 22725;
    const W2: i64 = 21407;
    const W3: i64 = 19266;
    const W4: i64 = 16383;
    const W5: i64 = 12873;
    const W6: i64 = 8867;
    const W7: i64 = 4520;
    let [a, b, c, d, e, f, g, h] = input.map(i64::from);
    let dc = W4 * a + round;
    let even = [
        dc + W2 * c + W4 * e + W6 * g,
        dc + W6 * c - W4 * e - W2 * g,
        dc - W6 * c - W4 * e + W2 * g,
        dc - W2 * c + W4 * e - W6 * g,
    ];
    let odd = [
        W1 * b + W3 * d + W5 * f + W7 * h,
        W3 * b - W7 * d - W1 * f - W5 * h,
        W5 * b - W1 * d + W7 * f + W3 * h,
        W7 * b - W5 * d + W3 * f - W1 * h,
    ];
    let mut out = [0; 8];
    for i in 0..4 {
        out[i] = ((even[i] + odd[i]) as i32) >> shift;
        out[7 - i] = ((even[i] - odd[i]) as i32) >> shift;
    }
    out
}
/// In-place inverse transform of an 8×8 block in natural coefficient order.
pub fn inverse_8x8(block: &mut [i32; 64]) {
    for row in block.as_chunks_mut::<8>().0 {
        let values = *row;
        let next = if values[1..].iter().all(|&x| x == 0) {
            [i32::from((values[0] << 3) as i16); 8]
        } else {
            axis(values, 1 << 10, 11).map(|n| i32::from(n as i16))
        };
        row.copy_from_slice(&next);
    }
    for x in 0..8 {
        let input = std::array::from_fn(|y| block[8 * y + x]);
        let output = axis(input, 16383 * ((1 << 19) / 16383), 20);
        for (y, s) in output.into_iter().enumerate() {
            block[8 * y + x] = s;
        }
    }
}
