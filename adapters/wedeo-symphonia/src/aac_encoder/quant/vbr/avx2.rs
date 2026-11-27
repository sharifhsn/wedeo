//! Four adjacent current gains share the same predecessor scan. The padded
//! lookup assigns infinite cost to deltas outside the AAC range [-60, 60].
use super::{Choice, SF_BITS};
use fearless_simd::{f64x4, prelude::*, x86::Avx2};

const COST: [f64; 520] = {
    let mut table = [f64::INFINITY; 520];
    let mut i = 0;
    while i < SF_BITS.len() {
        table[255 - 60 + i] = SF_BITS[i] as f64;
        i += 1;
    }
    table
};

pub(super) fn step(
    simd: Avx2,
    row: &[Choice],
    previous: &[Choice],
    prior: &[f64],
    next: &mut [f64],
    back: &mut [u8],
    lambda: f64,
) {
    simd.vectorize(|| {
        for (tile, (costs, indices)) in row
            .chunks(4)
            .zip(next[..row.len()].chunks_mut(4).zip(back.chunks_mut(4)))
        {
            let gain = 255 + usize::from(tile[0].gain);
            let mut best = f64x4::splat(simd, f64::INFINITY);
            let mut index = f64x4::splat(simd, 0.);
            for (j, (&cost, p)) in prior.iter().zip(previous).enumerate() {
                let start = gain - usize::from(p.gain);
                let candidate = f64x4::from_slice(simd, &COST[start..start + 4]) + cost;
                let improves = candidate.simd_lt(best);
                best = improves.select(candidate, best);
                index = improves.select(f64x4::splat(simd, j as f64), index);
            }
            let mut best_lanes = [0.; 4];
            best.store_slice(&mut best_lanes);
            let mut index_lanes = [0.; 4];
            index.store_slice(&mut index_lanes);
            for (i, p) in tile.iter().enumerate() {
                costs[i] = best_lanes[i] + p.bits + p.weighted_error / lambda;
                indices[i] = index_lanes[i] as u8;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::super::Trellis;
    use super::*;

    #[test]
    fn fine_grid_matches_scalar_costs_and_predecessors() {
        if fearless_simd::Level::new().as_avx2().is_none() {
            return;
        }
        for width in 1..=16 {
            // Two identical-cost predecessors, empty bands, SIMD tails and
            // gain differences on either side of +/-60 occur in these rows.
            let rows: Vec<Vec<Choice>> = [0, 60, 0, 12, 72, 22, 14]
                .into_iter()
                .enumerate()
                .map(|(band, first)| {
                    if band == 2 {
                        return Vec::new();
                    }
                    (0..width + band % 3)
                        .map(|i| Choice {
                            gain: (first + i) as u8,
                            bits: ((i / 2 + band) % 5) as f64,
                            weighted_error: ((i / 2 + 3 * band) % 7) as f64,
                            log_nmr: i as f64 * 0.25,
                        })
                        .collect()
                })
                .collect();
            let mut scalar = Trellis::new(rows.clone());
            scalar.simd = None;
            let mut vector = Trellis::new(rows);
            for lambda in [0.001, 0.125, 1., 64., 8192.] {
                let mut reference = [255; 7];
                let mut actual = reference;
                assert_eq!(
                    scalar.solve(lambda, &mut reference),
                    vector.solve(lambda, &mut actual)
                );
                assert_eq!(actual, reference);
                assert_eq!(vector.back, scalar.back);
                assert_eq!(vector.cost, scalar.cost);
            }
        }
    }
}
