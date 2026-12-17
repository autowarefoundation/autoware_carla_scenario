//! A seeded, scrambled six-dimensional Sobol sequence.
//!
//! The Python optimizer draws its seeds with
//! `torch.quasirandom.SobolEngine(dimension=6, scramble=True, seed=seed)`.
//! This follows the same recipe -- Joe & Kuo's direction numbers
//! (`new-joe-kuo-6.21201`), the first dimension van der Corput's, 30 bits,
//! a random lower-triangular linear matrix scramble of each dimension's
//! direction numbers, and a random digital shift, the sequence starting at
//! the shift and walking in Gray-code order -- but draws its random bits from
//! SplitMix64 rather than torch's generator. The points are therefore *not*
//! torch's: the same seed gives a different, equally well stratified set.
//! What the optimizer relies on holds for both and is tested here: the draw
//! is deterministic in the seed, every point lies inside the unit box, and
//! each dimension of the first `2^k` points falls one to each of `2^k`
//! equal cells (the linear scramble and the shift both preserve that).

/// Bits of resolution, as torch's `SobolEngine.MAXBIT`.
const BITS: usize = 30;

/// `(s, a, m)` for dimensions 2..=6 (`new-joe-kuo-6.21201`).
const DIRECTIONS: [(usize, u32, &[u32]); 5] = [
    (1, 0, &[1]),
    (2, 1, &[1, 3]),
    (3, 1, &[1, 3, 1]),
    (3, 2, &[1, 1, 1]),
    (4, 1, &[1, 1, 3, 3]),
];

/// How many dimensions this generator has.
pub const DIMENSION: usize = 6;

/// The direction numbers `v_k` of one dimension, each a `BITS`-bit binary
/// fraction (bit `BITS - 1` is the first binary digit).
fn direction_numbers(dim: usize) -> [u32; BITS] {
    let mut v = [0u32; BITS];
    if dim == 0 {
        for (k, x) in v.iter_mut().enumerate() {
            *x = 1u32 << (BITS - 1 - k);
        }
        return v;
    }
    let (s, a, m) = DIRECTIONS[dim - 1];
    for k in 0..BITS {
        if k < s {
            v[k] = m[k] << (BITS - 1 - k);
        } else {
            let mut x = v[k - s] ^ (v[k - s] >> s);
            for i in 1..s {
                if (a >> (s - 1 - i)) & 1 == 1 {
                    x ^= v[k - i];
                }
            }
            v[k] = x;
        }
    }
    v
}

/// SplitMix64, the generator's only source of randomness.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Digit `r` (0 = the first binary digit) of a `BITS`-bit fraction.
#[inline]
fn digit(x: u32, r: usize) -> u32 {
    (x >> (BITS - 1 - r)) & 1
}

/// The first `n` points of the scrambled sequence for `seed`, in `[0, 1)^6`.
pub fn draw(n: usize, seed: u64) -> Vec<[f64; DIMENSION]> {
    let mut state = seed ^ 0x5DEE_CE66_D1CE_5EED;
    let mut directions = [[0u32; BITS]; DIMENSION];
    for (d, scrambled) in directions.iter_mut().enumerate() {
        let plain = direction_numbers(d);
        // A random lower-triangular binary matrix with a unit diagonal: digit
        // r of a scrambled number is digit r of the plain one plus a random
        // combination of its earlier digits, which keeps the stratification.
        let mut rows = [0u32; BITS];
        for (r, row) in rows.iter_mut().enumerate() {
            let below = if r == 0 {
                0
            } else {
                (splitmix64(&mut state) as u32) & ((1u32 << r) - 1)
            };
            *row = below | (1u32 << r);
        }
        for (k, v) in plain.iter().enumerate() {
            let mut out = 0u32;
            for (r, row) in rows.iter().enumerate() {
                let mut bit = 0;
                for p in 0..=r {
                    if (row >> p) & 1 == 1 {
                        bit ^= digit(*v, p);
                    }
                }
                out |= bit << (BITS - 1 - r);
            }
            scrambled[k] = out;
        }
    }
    let mut x = [0u32; DIMENSION];
    for value in x.iter_mut() {
        *value = (splitmix64(&mut state) >> 34) as u32;
    }
    let scale = (1u64 << BITS) as f64;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut p = [0.0; DIMENSION];
        for d in 0..DIMENSION {
            p[d] = x[d] as f64 / scale;
        }
        out.push(p);
        // Gray-code order: flip the direction number of the lowest zero bit.
        let c = ((!i).trailing_zeros() as usize).min(BITS - 1);
        for d in 0..DIMENSION {
            x[d] ^= directions[d][c];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_in_the_seed() {
        assert_eq!(draw(64, 0), draw(64, 0));
        assert_ne!(draw(64, 0), draw(64, 1));
    }

    #[test]
    fn inside_the_unit_box() {
        for p in draw(1024, 7) {
            assert!(p.iter().all(|x| (0.0..1.0).contains(x)));
        }
    }

    #[test]
    fn each_dimension_is_stratified() {
        for seed in [0, 1, 42] {
            for k in [1usize, 4, 6, 8] {
                let n = 1 << k;
                let points = draw(n, seed);
                for d in 0..DIMENSION {
                    let mut cells = vec![0usize; n];
                    for p in &points {
                        cells[(p[d] * n as f64) as usize] += 1;
                    }
                    assert!(
                        cells.iter().all(|c| *c == 1),
                        "seed {seed}, 2^{k} points, dimension {d}"
                    );
                }
            }
        }
    }

    #[test]
    fn pairs_of_dimensions_are_stratified() {
        // The (0, m, 2) net property of the first two dimensions: 64 points
        // land one in each of 8 x 8 cells.
        let points = draw(64, 3);
        let mut cells = [0usize; 64];
        for p in &points {
            cells[(p[0] * 8.0) as usize * 8 + (p[1] * 8.0) as usize] += 1;
        }
        assert!(cells.iter().all(|c| *c == 1));
    }

    #[test]
    fn unscrambled_directions() {
        assert_eq!(direction_numbers(0)[0], 1 << (BITS - 1));
        assert_eq!(direction_numbers(1)[0], 1 << (BITS - 1));
        assert_eq!(direction_numbers(1)[1], 3 << (BITS - 2));
    }
}
