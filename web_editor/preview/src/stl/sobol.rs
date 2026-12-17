//! A six-dimensional Sobol sequence (Joe & Kuo's direction numbers), with a
//! random digital shift for scrambling. Upstream draws its seeds with
//! `torch.quasirandom.SobolEngine(scramble=True)` (Owen scrambling); a
//! digital shift keeps the sequence's stratification, which is what the
//! sampling stage relies on, and needs a dozen lines.

const BITS: usize = 32;

/// `(s, a, m)` for dimensions 2..=6 (`new-joe-kuo-6.21201`).
const DIRECTIONS: [(usize, u32, &[u32]); 5] = [
    (1, 0, &[1]),
    (2, 1, &[1, 3]),
    (3, 1, &[1, 3, 1]),
    (3, 2, &[1, 1, 1]),
    (4, 1, &[1, 1, 3, 3]),
];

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

/// SplitMix64: the preview's only random source (seeded, no wall clock).
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The first `n` points of the scrambled sequence, in `[0, 1)^6`.
pub fn draw(n: usize, seed: u64) -> Vec<[f64; 6]> {
    let dirs: Vec<[u32; BITS]> = (0..6).map(direction_numbers).collect();
    let mut state = seed ^ 0x5DEE_CE66_D1CE_5EED;
    let shift: Vec<u32> = (0..6)
        .map(|_| (splitmix64(&mut state) >> 32) as u32)
        .collect();
    let mut x = [0u32; 6];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut p = [0.0; 6];
        for d in 0..6 {
            p[d] = (x[d] ^ shift[d]) as f64 / 4_294_967_296.0;
        }
        out.push(p);
        // Gray code: flip the direction number of the lowest zero bit of i.
        let c = (!i).trailing_zeros() as usize;
        for d in 0..6 {
            x[d] ^= dirs[d][c.min(BITS - 1)];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unshifted_first_points_are_sobol() {
        let dirs = direction_numbers(1);
        assert_eq!(dirs[0], 1 << 31);
        // Each dimension of the first 2^k points is stratified into 2^k
        // cells, whatever the shift.
        let pts = draw(64, 3);
        for d in 0..6 {
            let mut cells = [0usize; 64];
            for p in &pts {
                cells[(p[d] * 64.0) as usize] += 1;
            }
            assert!(cells.iter().all(|&c| c == 1), "dimension {d}");
        }
    }
}
