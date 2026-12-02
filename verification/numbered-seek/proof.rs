use vstd::prelude::*;
macro_rules! contract {
    ($vis:vis fn $name:ident($($args:tt)*) -> ($r:ident: $ret:ty)
     [$($spec:tt)*] [$($proof:tt)*] { $($body:tt)* }) => {
        vstd::prelude::verus! { $vis fn $name($($args)*) -> ($r: $ret) $($spec)* { proof { $($proof)* } $($body)* } }
    }
}
mod clock {
    use vstd::prelude::*;
    include!("../../bins/wedeo-cli/src/input_clock/image_sequence/clock.rs");
}

verus! {
pub mod model {
    use vstd::prelude::*;
    pub proof fn product_bound(a:int,b:int)
        requires 0 <= a <= u64::MAX, 0 <= b <= u32::MAX,
        ensures 0 <= a*b <= 0xFFFFFFFFFFFFFFFFFFFFFFFFint,
    {
        assert(0 <= a*b <= 79228162514264337593543950335int) by(nonlinear_arith)
            requires 0 <= a <= 18446744073709551615int, 0 <= b <= 4294967295int;
    }
    pub open spec fn tick(us: int, num: int, den: int, nearest: bool) -> int {
        let scale = den * 1_000_000;
        let q = (us*num + if nearest { scale/2 } else { 0 }) / scale;
        if q > i64::MAX { i64::MAX as int } else { q }
    }
}
}

verus! {
// FFmpeg subtracts the input seek rounded to whole packet ticks. For the
// default zero-origin accurate seek the trim filter keeps nonnegative PTS.
pub open spec fn ffmpeg_rebased(us:int, num:int, den:int, frame:int) -> int {
    frame - (us*num + (den*1_000_000)/2) / (den*1_000_000)
}

// One arbitrary index proves membership and the output ordinal for all
// pictures, including the empty suffix at/past EOF. The optional frame limit
// selects a prefix of this suffix. Input indices are in presentation order.
fn suffix_at(us:u64, num:u32, den:u32, frames:i64, end:i64, limit:i64, index:i64)
    requires
        0 < den, 0 < num, 0 <= frames, 0 <= limit, 0 <= index < frames <= end,
        (us as int*num as int + (den as int*1_000_000)/2)/(den as int*1_000_000) <= i64::MAX,
{
    let floor = clock::tick(us,num,den,false);
    let first = clock::tick(us,num,den,true);
    let kept = clock::rebase(index,first,end);
    proof {
        let n = us as int*num as int;
        let scale = den as int*1_000_000;
        model::product_bound(us as int, num as int);
        vstd::arithmetic::div_mod::lemma_div_is_ordered(n,n+scale/2,scale);
        assert(floor <= first);
        let ordinal = ffmpeg_rebased(us as int,num as int,den as int,index as int);
        let expected = 0 <= ordinal < limit;
        let actual = floor <= index && match kept { Some(k) => k < limit, None => false };
        assert(actual == expected);
        if actual {
            assert(kept == Some(ordinal as i64));
        }
        let remaining = if first < frames { frames as int-first as int } else { 0 };
        let count = if remaining < limit { remaining } else { limit as int };
        assert(expected == (0 <= ordinal < count));
    }
}

// Surjectivity and strict order: every ordinal below the count corresponds
// to exactly one in-bounds source picture. Consecutive ordinals are adjacent.
proof fn suffix_order(first:int, frames:int, limit:int, ordinal:int, other:int)
    requires 0 <= first, 0 <= frames, 0 <= limit, 0 <= ordinal,
             ordinal < frames-first, ordinal < limit,
    ensures
        first <= first+ordinal < frames,
        first+ordinal-first == ordinal,
        other-first == ordinal ==> other == first+ordinal,
        ordinal+1 < frames-first ==> first+ordinal < first+(ordinal+1) < frames,
{}
}
