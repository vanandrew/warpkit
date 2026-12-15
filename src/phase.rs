//! Phase wrapping in plain arithmetic.
//!
//! MEDIC used to wrap phase with `np.angle(np.exp(1j * x))`. numpy hands
//! complex `exp` and `arctan2` to the platform's C maths library, whose last
//! bits differ between macOS and Linux, so the wrapped phase, and from it
//! MEDIC's output, differed by an ulp or two between platforms. [`wrap`]
//! uses only division, multiplication, subtraction and rounding, which IEEE
//! 754 rounds correctly everywhere (and Rust never fuses), so it gives the
//! same bits on every platform. It is also closer to the exact wrap: it
//! does not go through float32 `cos` and `sin`, and a phase already in
//! [-pi, pi] comes back unchanged.

/// 2*pi in float64.
const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

/// `x` minus the multiple of 2*pi nearest to it, in [-pi, pi] (to float32
/// rounding): what `np.angle(np.exp(1j * x))` computes up to the last bits.
///
/// Computed in float64 and rounded once to float32. A non-finite `x` gives
/// NaN, as numpy's complex `exp` does.
#[inline]
pub fn wrap(x: f32) -> f32 {
    let x = x as f64;
    let turns = (x / TWO_PI).round_ties_even();
    // with no turn to remove keep x as it is: x - 2*pi*(-0.0) would turn
    // -0.0 into +0.0
    if turns == 0.0 {
        x as f32
    } else {
        (x - TWO_PI * turns) as f32
    }
}

/// [`wrap`] each value of `phase` in place.
pub fn wrap_phase(phase: &mut [f32]) {
    for p in phase {
        *p = wrap(*p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn phase_in_range_is_unchanged() {
        for x in [0.0f32, -0.0, 1.0, -1.0, 3.0, -3.0, PI - 1e-6, -PI + 1e-6] {
            assert_eq!(wrap(x).to_bits(), x.to_bits(), "{x}");
        }
    }

    #[test]
    fn whole_turns_are_removed() {
        for k in -50..=50 {
            for x in [0.5f32, -2.0, 3.0] {
                let shifted = (x as f64 + k as f64 * TWO_PI) as f32;
                assert!((wrap(shifted) - x).abs() < 1e-4, "{x} + {k} turns");
            }
        }
        let w = wrap(1.5 * PI);
        assert!((w + 0.5 * PI).abs() < 1e-6);
    }

    #[test]
    fn result_lies_in_minus_pi_to_pi() {
        let mut x = -1000.0f32;
        while x < 1000.0 {
            let w = wrap(x);
            assert!(w.abs() <= PI, "{x} -> {w}");
            x += 0.37;
        }
    }

    #[test]
    fn non_finite_gives_nan() {
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(wrap(x).is_nan());
        }
        let mut v = [4.0f32, f32::NAN];
        wrap_phase(&mut v);
        assert!((v[0] - (4.0 - 2.0 * PI)).abs() < 1e-6 && v[1].is_nan());
    }
}
