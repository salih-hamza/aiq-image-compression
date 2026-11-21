//! Adaptive binary range coder (LZMA style) + a bit-cost estimator.
//!
//! Everything that is written to the bitstream goes through the `Coder` trait.
//! The same "symmetric" coding functions are used by the encoder (which knows the
//! values), the decoder (which reconstructs them from the returned bits) and the
//! cost estimator (which only counts bits, used by the oracle mode decision).

use std::sync::OnceLock;

pub const PROB_BITS: u32 = 12;
pub const PROB_ONE: u16 = 1 << PROB_BITS;
pub const PROB_INIT: u16 = PROB_ONE / 2;
const MOVE_BITS: u32 = 5;
const TOP: u32 = 1 << 24;

/// AIQ4 "fast start" adaptation (2026-11-21): the top 4 bits of a context hold how many
/// symbols it has seen (up to 15), the low 12 bits the probability. A fresh context moves
/// in big steps and settles to the usual 1/32 rate, so short streams (strips) learn fast.
const RATE: [u32; 16] = rate_table();

const fn rate_table() -> [u32; 16] {
    [1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5]
}

#[inline]
fn split(p: u16, fast: bool) -> (u32, usize) {
    if fast {
        ((p & 0x0FFF) as u32, (p >> 12) as usize)
    } else {
        (p as u32, 0)
    }
}

#[inline]
fn update(p: &mut u16, pr: u32, c: usize, bit: u32, fast: bool) {
    let sh = if fast { RATE[c] } else { MOVE_BITS };
    let pr = if bit == 0 { pr + ((PROB_ONE as u32 - pr) >> sh) } else { pr - (pr >> sh) };
    *p = if fast { (((c + 1).min(15) as u16) << 12) | pr as u16 } else { pr as u16 };
}

pub trait Coder {
    /// Code one bit with adaptive probability `p` (probability of a 0, in 1/4096).
    /// The encoder returns `bit`; the decoder ignores `bit` and returns the decoded bit.
    fn bit(&mut self, p: &mut u16, bit: u32) -> u32;
    /// Code one equiprobable bit.
    fn bypass(&mut self, bit: u32) -> u32;
}

// ---------------------------------------------------------------- encoder
pub struct Encoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
    fast: bool,
}

impl Encoder {
    pub fn new() -> Self {
        Self::with_fast(false)
    }
    /// `fast`: AIQ4 fast-start context adaptation (see `RATE`).
    pub fn with_fast(fast: bool) -> Self {
        Encoder { low: 0, range: 0xFFFF_FFFF, cache: 0, cache_size: 1, out: Vec::new(), fast }
    }

    fn shift_low(&mut self) {
        if (self.low as u32) < 0xFF00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = (self.low & 0x00FF_FFFF) << 8;
    }

    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

impl Coder for Encoder {
    #[inline]
    fn bit(&mut self, p: &mut u16, bit: u32) -> u32 {
        let (pr, c) = split(*p, self.fast);
        let bound = (self.range >> PROB_BITS) * pr;
        if bit == 0 {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        update(p, pr, c, bit, self.fast);
        while self.range < TOP {
            self.range <<= 8;
            self.shift_low();
        }
        bit
    }

    #[inline]
    fn bypass(&mut self, bit: u32) -> u32 {
        self.range >>= 1;
        if bit != 0 {
            self.low += self.range as u64;
        }
        while self.range < TOP {
            self.range <<= 8;
            self.shift_low();
        }
        bit
    }
}

// ---------------------------------------------------------------- decoder
pub struct Decoder<'a> {
    code: u32,
    range: u32,
    data: &'a [u8],
    pos: usize,
    fast: bool,
}

impl<'a> Decoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self::with_fast(data, false)
    }
    pub fn with_fast(data: &'a [u8], fast: bool) -> Self {
        let mut d = Decoder { code: 0, range: 0xFFFF_FFFF, data, pos: 0, fast };
        for _ in 0..5 {
            d.code = (d.code << 8) | d.next() as u32;
        }
        d
    }

    #[inline]
    fn next(&mut self) -> u8 {
        let b = if self.pos < self.data.len() { self.data[self.pos] } else { 0 };
        self.pos += 1;
        b
    }
}

impl<'a> Coder for Decoder<'a> {
    #[inline]
    fn bit(&mut self, p: &mut u16, _bit: u32) -> u32 {
        let (pr, c) = split(*p, self.fast);
        let bound = (self.range >> PROB_BITS) * pr;
        let b = if self.code < bound {
            self.range = bound;
            0
        } else {
            self.code -= bound;
            self.range -= bound;
            1
        };
        update(p, pr, c, b, self.fast);
        while self.range < TOP {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next() as u32;
        }
        b
    }

    #[inline]
    fn bypass(&mut self, _bit: u32) -> u32 {
        self.range >>= 1;
        let b = if self.code >= self.range {
            self.code -= self.range;
            1
        } else {
            0
        };
        while self.range < TOP {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next() as u32;
        }
        b
    }
}

// ---------------------------------------------------------------- cost estimator
fn cost_table() -> &'static [f32] {
    static T: OnceLock<Vec<f32>> = OnceLock::new();
    T.get_or_init(|| {
        (0..=PROB_ONE as usize)
            .map(|p| {
                let p = (p.max(1)) as f64 / PROB_ONE as f64;
                (-p.log2()) as f32
            })
            .collect()
    })
}

/// Counts the bits a symbol sequence would cost with the *current* probabilities.
/// It does not adapt the probabilities (so the real coder state is untouched).
pub struct CostEst {
    pub bits: f32,
    table: &'static [f32],
}

impl CostEst {
    pub fn new() -> Self {
        CostEst { bits: 0.0, table: cost_table() }
    }
}

impl Coder for CostEst {
    #[inline]
    fn bit(&mut self, p: &mut u16, bit: u32) -> u32 {
        // the low 12 bits are the probability in both context formats
        let p0 = *p & 0x0FFF;
        let pr = if bit == 0 { p0 } else { PROB_ONE - p0 };
        self.bits += self.table[pr as usize];
        bit
    }

    #[inline]
    fn bypass(&mut self, bit: u32) -> u32 {
        self.bits += 1.0;
        bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_bits() {
        let mut state: u32 = 12345;
        let mut bits = Vec::new();
        for _ in 0..100_000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            bits.push(((state >> 16) % 10 < 2) as u32);
        }
        let mut enc = Encoder::new();
        let mut ctx = [PROB_INIT; 4];
        for (i, &b) in bits.iter().enumerate() {
            if i % 7 == 0 {
                enc.bypass(b);
            } else {
                enc.bit(&mut ctx[i % 4], b);
            }
        }
        let data = enc.finish();
        let mut dec = Decoder::new(&data);
        let mut ctx = [PROB_INIT; 4];
        for (i, &b) in bits.iter().enumerate() {
            let d = if i % 7 == 0 { dec.bypass(0) } else { dec.bit(&mut ctx[i % 4], 0) };
            assert_eq!(d, b, "bit {i}");
        }
        assert!(data.len() < bits.len() / 8);
    }
}
