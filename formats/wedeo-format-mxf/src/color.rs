//! SMPTE colour labels corresponding to the H.273 values in FFmpeg's mxf.c.
use veloce_mxf::{ColorSpace, PictureInfo, Ul};
use wedeo_core::*;
// (CICP code point, UL registry version, property value). Keep primary
// mappings first where two CICP values share one registered label.
const PRIMARIES: &[(u8, u8, u8)] = &[
    (6, 6, 1),
    (5, 6, 2),
    (1, 6, 3),
    (9, 13, 4),
    (10, 13, 5),
    (12, 13, 6),
    (10, 13, 8),
    (11, 13, 10),
    (7, 6, 1),
];
const TRC: &[(u8, u8, u8)] = &[
    (4, 1, 1),
    (1, 1, 2),
    (7, 1, 3),
    (1, 1, 4),
    (12, 6, 5),
    (8, 6, 6),
    (17, 8, 7),
    (11, 13, 8),
    (14, 14, 9),
    (16, 13, 10),
    (18, 13, 11),
    (5, 1, 1),
    (6, 1, 2),
    (15, 14, 9),
];
const SPACE: &[(u8, u8, u8)] = &[
    (5, 1, 1),
    (1, 1, 2),
    (7, 6, 3),
    (8, 13, 4),
    (0, 13, 5),
    (9, 13, 6),
    (6, 1, 1),
];

fn label(code: u8, kind: u8, table: &[(u8, u8, u8)]) -> Option<[u8; 16]> {
    let &(_, ver, id) = table.iter().find(|&&(v, _, _)| v == code)?;
    Some([6, 14, 43, 52, 4, 1, 1, ver, 4, 1, 1, 1, kind, id, 0, 0])
}
fn cicp(ul: Option<Ul>, kind: u8, table: &[(u8, u8, u8)]) -> Option<u8> {
    let b = ul?.0;
    if b[..7] != [6, 14, 43, 52, 4, 1, 1] || b[8..13] != [4, 1, 1, 1, kind] {
        return None;
    }
    table.iter().find(|&&(_, _, id)| id == b[13]).map(|e| e.0)
}
pub fn labels(c: ColorDesc) -> ColorSpace {
    ColorSpace::Labels {
        transfer: label(c.transfer as u8, 1, TRC),
        equations: label(c.matrix as u8, 2, SPACE),
        primaries: label(c.primaries as u8, 3, PRIMARIES),
    }
}
pub fn refine(c: &mut ColorDesc, d: &PictureInfo) {
    if let Some(n) = cicp(d.transfer_characteristic, 1, TRC) {
        c.transfer = TransferCharacteristic::from_cicp(n);
    }
    if let Some(n) = cicp(d.color_primaries, 3, PRIMARIES) {
        c.primaries = ColorPrimaries::from_cicp(n);
    }
    if let Some(n) = cicp(d.coding_equations, 2, SPACE) {
        c.matrix = MatrixCoefficients::from_cicp(n);
    }
    if let (8..=16, Some(black), Some(white), Some(range)) = (
        d.component_depth,
        d.black_ref_level,
        d.white_ref_level,
        d.color_range,
    ) {
        let bits = d.component_depth;
        if black == 0 && white == (1 << bits) - 1 && (range == white || range == white + 1) {
            c.range = ColorRange::Full;
        } else if black == 16 << (bits - 8)
            && white == 235 << (bits - 8)
            && range == (224 << (bits - 8)) + 1
        {
            c.range = ColorRange::Limited;
        }
    }
}
