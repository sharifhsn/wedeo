// Shared executable bodies. Cargo erases the contracts; Verus checks the same bodies.
contract! {
    pub(crate) fn tick(us: u64, fps_num: u32, fps_den: u32, nearest: bool) -> (r: i64)
    [requires fps_den > 0,
     ensures r == crate::model::tick(us as int, fps_num as int, fps_den as int, nearest),]
    [crate::model::product_bound(us as int, fps_num as int);]
    {
        let denominator = u128::from(fps_den) * 1_000_000;
        let numerator = u128::from(us) * u128::from(fps_num);
        let bias = if nearest { denominator / 2 } else { 0 };
        let q = (numerator + bias) / denominator;
        if q > i64::MAX as u128 { i64::MAX } else { q as i64 }
    }
}

contract! {
    pub(crate) fn rebase(frame: i64, start: i64, end: i64) -> (r: Option<i64>)
    [requires 0 <= start,
     ensures match r {
         Some(n) => start <= frame < end && n as int == frame as int - start as int,
         None => frame < start || frame >= end,
     },]
    []
    {
        if frame < start || frame >= end { None } else { Some(frame - start) }
    }
}
