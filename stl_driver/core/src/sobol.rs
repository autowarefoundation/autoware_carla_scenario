//! A seeded, scrambled six-dimensional Sobol sequence: torch's.
//!
//! The Python optimizer drew its seeds with
//! `torch.quasirandom.SobolEngine(dimension=6, scramble=True, seed=seed)`,
//! and this draws the same points, bit for bit (`torch_points`, below):
//! Joe & Kuo's direction numbers (`new-joe-kuo-6.21201`), the first
//! dimension van der Corput's, 30 bits, scrambled as `SobolEngine._scramble`
//! scrambles them -- a random digital shift, then a random lower-triangular
//! linear matrix per dimension with a unit diagonal -- and walked from the
//! shift in Gray-code order. The random bits are torch's CPU generator's: an
//! MT19937 seeded with the low 32 bits of the seed, one 32-bit draw per bit,
//! `% 2` (`torch.randint(2, ...)`), the shift's `dim x 30` bits first and then
//! the matrices' `dim x 30 x 30`, row-major.
//!
//! The exact points matter more than they look. Any well stratified set
//! satisfies the optimizer's needs on paper, but which 64 plans the sampling
//! stage proposes decides whether one of them beats the carried plan by the
//! continuity margin: with points of its own (SplitMix64-drawn) the policy
//! cruised an empty 8 m/s road at 5.47 m/s where torch's cruised at 6.48
//! (#3569).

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

/// MT19937, as torch's CPU generator (`at::mt19937`) runs it.
struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    /// Seeded as `torch.Generator().manual_seed(seed)` seeds it: with the
    /// seed's low 32 bits (`init_genrand`).
    fn new(seed: u64) -> Mt19937 {
        let mut state = [0u32; 624];
        state[0] = seed as u32;
        for j in 1..624 {
            let previous = state[j - 1];
            state[j] = 1_812_433_253u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(j as u32);
        }
        Mt19937 { state, index: 624 }
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            for k in 0..624 {
                let y = (self.state[k] & 0x8000_0000) | (self.state[(k + 1) % 624] & 0x7fff_ffff);
                let mut next = self.state[(k + 397) % 624] ^ (y >> 1);
                if y & 1 == 1 {
                    next ^= 0x9908_b0df;
                }
                self.state[k] = next;
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// One `torch.randint(2, ...)` element.
    fn bit(&mut self) -> u32 {
        self.next_u32() % 2
    }
}

/// Digit `r` (0 = the first binary digit) of a `BITS`-bit fraction.
#[inline]
fn digit(x: u32, r: usize) -> u32 {
    (x >> (BITS - 1 - r)) & 1
}

/// The first `n` points of the scrambled sequence for `seed`, in `[0, 1)^6`:
/// `SobolEngine(6, scramble=True, seed=seed).draw(n)`.
pub fn draw(n: usize, seed: u64) -> Vec<[f64; DIMENSION]> {
    let mut rng = Mt19937::new(seed);
    // The digital shift: bit j of dimension d's shift is the draw (d, j).
    let mut x = [0u32; DIMENSION];
    for value in x.iter_mut() {
        for j in 0..BITS {
            *value |= rng.bit() << j;
        }
    }
    let mut directions = [[0u32; BITS]; DIMENSION];
    for (d, scrambled) in directions.iter_mut().enumerate() {
        // Row r, column c of a random binary matrix, drawn whole and then
        // made lower triangular with a unit diagonal: digit r of a scrambled
        // number is digit r of the plain one plus a random combination of its
        // earlier digits, which keeps the stratification.
        let mut rows = [0u32; BITS];
        for (r, row) in rows.iter_mut().enumerate() {
            for c in 0..BITS {
                if rng.bit() == 1 && c < r {
                    *row |= 1 << c;
                }
            }
            *row |= 1 << r;
        }
        for (k, v) in direction_numbers(d).iter().enumerate() {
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

    /// torch's own points (`tests/data/torch_sobol.json`), bit for bit.
    #[test]
    fn torch_points() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/data/torch_sobol.json")).unwrap();
        for (seed, expected) in fixture["points"].as_object().unwrap() {
            let seed: u64 = seed.parse().unwrap();
            let expected = expected.as_array().unwrap();
            let points = draw(expected.len(), seed);
            for (i, (point, want)) in points.iter().zip(expected).enumerate() {
                for d in 0..DIMENSION {
                    assert_eq!(
                        point[d] * (1u64 << BITS) as f64,
                        want[d].as_u64().unwrap() as f64,
                        "seed {seed}, point {i}, dimension {d}"
                    );
                }
            }
        }
    }

    /// torch's `randint(2, (20,))` after `manual_seed(0)`.
    #[test]
    fn torch_random_bits() {
        let mut rng = Mt19937::new(0);
        let bits: Vec<u32> = (0..20).map(|_| rng.bit()).collect();
        assert_eq!(
            bits,
            [0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1]
        );
    }

    #[test]
    fn unscrambled_directions() {
        assert_eq!(direction_numbers(0)[0], 1 << (BITS - 1));
        assert_eq!(direction_numbers(1)[0], 1 << (BITS - 1));
        assert_eq!(direction_numbers(1)[1], 3 << (BITS - 2));
    }
}
