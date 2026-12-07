//! HDR bridge for DLSS 5 NR (`LARP_DLSS_NR_HDR=1`, off by default).
//!
//! With HDR10 on, the title renders its picture itself in PQ / BT.2020
//! (`R10G10B10A2_UNORM`), and NR would read those codes as SDR. The bridge
//! (shader passes `PASS 2` / `PASS 3` in `shaders.rs`):
//! - prep: PQ -> nits (BT.2020) -> BT.709 relative to paper white -> negatives
//!   clamped -> [`tone`] (identity to [`KNEE`], invertible shoulder reaching 1
//!   at the display's peak) -> gamma 2.2: the SDR picture NR already accepts;
//! - resolve: `delta = k * (inv(NR) - inv(in_q))` in linear BT.709, where
//!   `in_q` is the prep value recomputed and rounded as the NR surface stores
//!   it; faded to 0 between [`FADE_LO`] and [`FADE_HI`] times paper white
//!   (highlights stay the title's: near white the inverse's slope would turn a
//!   tiny NR change into tens of nits), converted to BT.2020 and added to the
//!   *unclamped* original, so colours outside BT.709 are kept.
//!
//! This file is the Rust copy of the HLSL for the tests. Keep both in step:
//! the constants below appear verbatim in `shaders.rs` `SOURCE`
//! (test `hlsl_has_the_same_constants`); the knee, fade and white point reach
//! the shader as root constants from [`Params`].

pub(crate) const PQ_M1: f32 = 0.1593017578125;
pub(crate) const PQ_M2: f32 = 78.84375;
pub(crate) const PQ_C1: f32 = 0.8359375;
pub(crate) const PQ_C2: f32 = 18.8515625;
pub(crate) const PQ_C3: f32 = 18.6875;
/// SDR encoding handed to NR (the same 2.2 `planes.rs` assumes for the interface).
pub(crate) const SDR_GAMMA: f32 = 2.2;
/// Linear (relative to paper white) below this: the tone map is the identity.
pub(crate) const KNEE: f32 = 0.75;
/// NR's change is applied in full up to this (max channel, x paper white) ...
pub(crate) const FADE_LO: f32 = 1.0;
/// ... and not at all from this up.
pub(crate) const FADE_HI: f32 = 2.0;

/// BT.709 -> BT.2020 (linear), as `planes.rs`.
pub(crate) const BT709_TO_2020: [[f32; 3]; 3] = [
    [0.6274039, 0.3292830, 0.0433131],
    [0.0690973, 0.9195404, 0.0113623],
    [0.0163914, 0.0880133, 0.8955953],
];
/// BT.2020 -> BT.709 (linear): the inverse of [`BT709_TO_2020`].
pub(crate) const BT2020_TO_709: [[f32; 3]; 3] = [
    [1.6604910, -0.5876411, -0.0728499],
    [-0.1245505, 1.1328999, -0.0083494],
    [-0.0181507, -0.1005789, 1.1187296],
];

/// The bridge's root constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Params {
    pub paper_white: f32,
    /// Where the tone map reaches 1: the display's peak over paper white.
    pub white_rel: f32,
    pub knee: f32,
    pub fade_lo: f32,
    pub fade_hi: f32,
    /// `hdr_bridge_curve = maxrgb`: the shoulder scales the three channels by the
    /// largest one's curve, so the channel ratios (saturation) are the same in SDR and HDR.
    pub max_rgb: bool,
}

impl Params {
    /// `paper_white` and `max_nits` as `crate::hdr` gives them.
    pub(crate) fn new(paper_white: f32, max_nits: f32) -> Self {
        let paper_white = paper_white.max(1.0);
        Self {
            paper_white,
            // A white point inside the fade would leave the shoulder no room.
            white_rel: (max_nits / paper_white).max(FADE_HI * 1.25),
            knee: KNEE,
            fade_lo: FADE_LO,
            fade_hi: FADE_HI,
            max_rgb: false,
        }
    }
}

/// Whether the bridge runs: asked, the swap chain is HDR10 and NR is handed the 10-bit PQ picture.
pub(crate) fn wanted(asked: bool, hdr_active: bool, src_is_r10g10b10a2: bool) -> bool {
    asked && hdr_active && src_is_r10g10b10a2
}

pub(crate) fn pq_to_nits(e: f32) -> f32 {
    let p = e.clamp(0.0, 1.0).powf(1.0 / PQ_M2);
    ((p - PQ_C1).max(0.0) / (PQ_C2 - PQ_C3 * p)).powf(1.0 / PQ_M1) * 10000.0
}

pub(crate) fn nits_to_pq(n: f32) -> f32 {
    let y = (n / 10000.0).clamp(0.0, 1.0).powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y)).powf(PQ_M2)
}

pub(crate) fn mul(m: &[[f32; 3]; 3], c: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| m[i][0] * c[0] + m[i][1] * c[1] + m[i][2] * c[2])
}

/// Identity to the knee, then a Reinhard-extended shoulder reaching 1 at `white_rel` (C1 at the knee).
pub(crate) fn tone(x: f32, p: &Params) -> f32 {
    if x <= p.knee {
        return x;
    }
    let uw = (p.white_rel - p.knee) / (1.0 - p.knee);
    let u = ((x - p.knee) / (1.0 - p.knee)).min(uw);
    p.knee + (1.0 - p.knee) * u * (1.0 + u / (uw * uw)) / (1.0 + u)
}

/// Exact inverse of [`tone`] on `[0, 1]` (the root of its quadratic, in the form that does not cancel).
pub(crate) fn tone_inv(y: f32, p: &Params) -> f32 {
    if y <= p.knee {
        return y;
    }
    let uw = (p.white_rel - p.knee) / (1.0 - p.knee);
    let v = ((y - p.knee) / (1.0 - p.knee)).min(1.0);
    let a = 1.0 - v;
    let u = 2.0 * v / (a + (a * a + 4.0 * v / (uw * uw)).sqrt());
    p.knee + (1.0 - p.knee) * u
}

/// PQ picture -> the SDR value prep writes (before the surface's rounding).
pub(crate) fn sdr_from_pq(pq: [f32; 3], p: &Params) -> [f32; 3] {
    let rel = rel709_from_pq(pq, p).map(|c| c.max(0.0));
    if p.max_rgb {
        let s = max_rgb_scale(rel, p, tone);
        return rel.map(|c| (c * s).powf(1.0 / SDR_GAMMA));
    }
    rel.map(|c| tone(c, p).powf(1.0 / SDR_GAMMA))
}

/// The factor `curve` gives the largest channel, for all three (1 below the knee).
fn max_rgb_scale(c: [f32; 3], p: &Params, curve: fn(f32, &Params) -> f32) -> f32 {
    let m = c[0].max(c[1]).max(c[2]);
    if m > p.knee { curve(m, p) / m } else { 1.0 }
}

/// Unclamped linear BT.709 relative to paper white.
pub(crate) fn rel709_from_pq(pq: [f32; 3], p: &Params) -> [f32; 3] {
    mul(&BT2020_TO_709, pq.map(pq_to_nits)).map(|c| c / p.paper_white)
}

pub(crate) fn rel_from_sdr(s: f32, p: &Params) -> f32 {
    tone_inv(s.clamp(0.0, 1.0).powf(SDR_GAMMA), p)
}

/// [`rel_from_sdr`] for a pixel: per channel, or by the largest channel with `max_rgb`.
pub(crate) fn rel_from_sdr3(s: [f32; 3], p: &Params) -> [f32; 3] {
    if !p.max_rgb {
        return s.map(|c| rel_from_sdr(c, p));
    }
    let t = s.map(|c| c.clamp(0.0, 1.0).powf(SDR_GAMMA));
    let k = max_rgb_scale(t, p, tone_inv);
    t.map(|c| c * k)
}

/// What the NR surface stores: fp16 (default) or rgba8 (`color_format = rgba8`).
pub(crate) fn as_nr_surface(c: f32, rgba8: bool) -> f32 {
    if rgba8 {
        (c * 255.0).round() / 255.0
    } else {
        round_f16(c)
    }
}

/// f32 rounded to the nearest f16 (ties to even); normal range only, enough for `[0, 1]` above 2^-14.
fn round_f16(c: f32) -> f32 {
    if c.abs() < 6.1035156e-5 {
        // f16 subnormals: a fixed step of 2^-24.
        return (c * 16_777_216.0).round() / 16_777_216.0;
    }
    let bits = c.to_bits();
    let lsb = (bits >> 13) & 1;
    f32::from_bits((bits + 0x0fff + lsb) & !0x1fff)
}

fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `PASS 3` without split screen or HUD: the PQ output for the PQ input
/// `orig`, NR's SDR output `nr` and the blend gain `k` (1 for `direct`).
pub(crate) fn resolve(orig: [f32; 3], nr: [f32; 3], k: f32, rgba8: bool, p: &Params) -> [f32; 3] {
    let orig = orig.map(|c| if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 });
    let rel = rel709_from_pq(orig, p);
    let in_q = sdr_from_pq(orig, p).map(|c| as_nr_surface(c, rgba8));
    let nr = nr.map(|c| if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 });
    let m = rel[0].max(rel[1]).max(rel[2]);
    let fade = 1.0 - smoothstep(p.fade_lo, p.fade_hi, m);
    let (a, b) = (rel_from_sdr3(nr, p), rel_from_sdr3(in_q, p));
    let d709: [f32; 3] = std::array::from_fn(|i| (a[i] - b[i]) * k * fade);
    let d2020 = mul(&BT709_TO_2020, d709).map(|c| c * p.paper_white);
    if d2020 == [0.0; 3] {
        // No change: the input as it was, not its round trip.
        return orig;
    }
    std::array::from_fn(|i| nits_to_pq((pq_to_nits(orig[i]) + d2020[i]).max(0.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The user's setup: paper white 203, an OLED of about 1000 nits.
    fn params() -> Params {
        Params::new(203.0, 1000.0)
    }

    fn pq_inputs() -> Vec<[f32; 3]> {
        let mut out = Vec::new();
        // Greys from black to 10000 nits, and saturated BT.2020 colours (outside BT.709).
        for i in 0..=200 {
            let n = 10000.0 * (i as f32 / 200.0).powi(4);
            let g = nits_to_pq(n);
            out.push([g; 3]);
            out.push([g, nits_to_pq(n * 0.05), nits_to_pq(n * 0.01)]);
            out.push([nits_to_pq(n * 0.02), g, nits_to_pq(n * 0.3)]);
            out.push([nits_to_pq(n * 0.1), nits_to_pq(n * 0.2), g]);
        }
        out
    }

    #[test]
    fn hdr_bridge_pq_round_trip() {
        // Worst error measured as 10-bit codes (the swap chain's precision).
        let mut worst = 0.0f32;
        for i in 0..=1023 {
            let e = i as f32 / 1023.0;
            worst = worst.max((nits_to_pq(pq_to_nits(e)) - e).abs() * 1023.0);
        }
        assert!(worst < 0.05, "PQ round trip off by {worst} 10-bit codes");
        // Known points of ST.2084.
        assert!((nits_to_pq(10000.0) - 1.0).abs() < 1e-5);
        assert!((nits_to_pq(100.0) - 0.5081).abs() < 1e-3);
        assert!((pq_to_nits(0.5081) - 100.0).abs() < 0.2);
        assert!((nits_to_pq(1000.0) - 0.7518).abs() < 1e-3);
    }

    #[test]
    fn hdr_bridge_gamut_matrices_are_inverse() {
        for (i, c) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].into_iter().enumerate() {
            let back = mul(&BT2020_TO_709, mul(&BT709_TO_2020, c));
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((back[j] - want).abs() < 2e-5, "column {i} row {j}: {}", back[j]);
            }
        }
        // White stays white.
        let w = mul(&BT2020_TO_709, [1.0; 3]);
        assert!(w.iter().all(|c| (c - 1.0).abs() < 2e-5), "{w:?}");
    }

    #[test]
    fn hdr_bridge_tone_map_round_trip() {
        let p = params();
        assert!((tone(p.white_rel, &p) - 1.0).abs() < 1e-6);
        assert_eq!(tone(0.5, &p), 0.5);
        let mut worst = 0.0f32;
        let mut last = -1.0;
        for i in 0..=10000 {
            let x = p.white_rel * i as f32 / 10000.0;
            let y = tone(x, &p);
            assert!(y > last || x == 0.0, "tone map not increasing at {x}");
            last = y;
            worst = worst.max((tone_inv(y, &p) - x).abs() / x.max(1.0));
        }
        assert!(worst < 2e-4, "tone map round trip relative error {worst}");
        // Continuous at the knee.
        assert!((tone(KNEE + 1e-4, &p) - (KNEE + 1e-4)).abs() < 1e-5);
        // Whole chain: PQ -> SDR -> back, inside the display range.
        for i in 0..=100 {
            let n = p.paper_white * p.white_rel * i as f32 / 100.0;
            let s = sdr_from_pq([nits_to_pq(n); 3], &p)[0];
            let back = rel_from_sdr(s, &p) * p.paper_white;
            assert!((back - n).abs() <= 0.002 * n.max(1.0), "{n} nits came back as {back}");
        }
    }

    /// NR handing back exactly what it was given leaves the picture as it was,
    /// above paper white and outside BT.709 too, for both NR surface formats and any gain.
    #[test]
    fn hdr_bridge_identity_nr_is_exact() {
        for p in [params(), Params { max_rgb: true, ..params() }] {
        for rgba8 in [false, true] {
            for k in [1.0, 2.0, 5.0] {
                for orig in pq_inputs() {
                    let nr = sdr_from_pq(orig, &p).map(|c| as_nr_surface(c, rgba8));
                    let out = resolve(orig, nr, k, rgba8, &p);
                    assert_eq!(out, orig, "max_rgb {} rgba8 {rgba8} k {k}", p.max_rgb);
                }
            }
        }
        }
    }

    /// One 8-bit step of NR's output moves the HDR picture by little, wherever it is
    /// (the fade keeps the steep part of the inverse out), and not at all above the fade.
    #[test]
    fn hdr_bridge_small_nr_change_stays_small() {
        for (max_nits, max_rgb) in [450.0, 600.0, 1000.0, 1500.0, 4000.0].into_iter().flat_map(|m| [(m, false), (m, true)]) {
            let p = Params { max_rgb, ..Params::new(203.0, max_nits) };
            let mut worst = 0.0f32;
            for i in 0..=2000 {
                let n = p.paper_white * p.white_rel * i as f32 / 2000.0;
                let orig = [nits_to_pq(n); 3];
                let in_q = sdr_from_pq(orig, &p).map(|c| as_nr_surface(c, false));
                for step in [1.0 / 255.0, -1.0 / 255.0] {
                    let nr = in_q.map(|c| (c + step).clamp(0.0, 1.0));
                    let out = resolve(orig, nr, 1.0, false, &p);
                    let moved = (pq_to_nits(out[1]) - pq_to_nits(orig[1])).abs() / p.paper_white;
                    worst = worst.max(moved);
                    if n > p.paper_white * FADE_HI * 1.001 {
                        assert_eq!(out, orig, "{n} nits is above the fade");
                    }
                }
            }
            assert!(worst < 0.1, "max {max_nits}: one step moved {worst} x paper white");
        }
    }

    /// Below paper white NR's change comes through as in SDR, scaled by the gain.
    #[test]
    fn hdr_bridge_change_below_paper_white_follows_nr() {
        let p = params();
        let orig = [nits_to_pq(0.3 * p.paper_white); 3];
        let in_q = sdr_from_pq(orig, &p).map(|c| as_nr_surface(c, false));
        let nr = in_q.map(|c| c - 0.05);
        let rel = |out: [f32; 3]| pq_to_nits(out[1]) / p.paper_white;
        let one = rel(resolve(orig, nr, 1.0, false, &p));
        let two = rel(resolve(orig, nr, 2.0, false, &p));
        let want = rel_from_sdr(nr[1], &p);
        assert!((one - want).abs() < 2e-3, "{one} vs {want}");
        assert!(((0.3 - two) - 2.0 * (0.3 - one)).abs() < 2e-3, "gain 2: {two}");
        // A darker NR gives a darker picture, never a brighter one.
        assert!(one < 0.3 && two < one);
    }

    /// NR's saturation change, as it made it in SDR, against what reaches the HDR picture.
    /// Bright skin (largest channel 0.8-0.95x paper white, inside the shoulder, before the fade).
    fn saturation_gain(p: &Params, scale: f32) -> f32 {
        let sat = |c: [f32; 3]| (c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])) / c[0].max(c[1]).max(c[2]);
        let rel = [1.0, 0.7, 0.4].map(|c| c * scale);
        let orig = mul(&BT709_TO_2020, rel).map(|c| nits_to_pq(c * p.paper_white));
        let in_q = sdr_from_pq(orig, p).map(|c| as_nr_surface(c, false));
        let mean = (in_q[0] + in_q[1] + in_q[2]) / 3.0;
        let nr = in_q.map(|c| mean + (c - mean) * 1.05);
        let sdr_change = sat(nr.map(|c| c.powf(SDR_GAMMA))) - sat(in_q.map(|c| c.powf(SDR_GAMMA)));
        let before = rel709_from_pq(orig, p);
        let after = rel709_from_pq(resolve(orig, nr, 1.0, false, p), p);
        (sat(after) - sat(before)) / sdr_change
    }

    #[test]
    fn hdr_bridge_max_rgb_keeps_nr_saturation_change() {
        let p = Params::new(203.0, 450.0);
        for scale in [0.8, 0.9, 0.95] {
            let g = saturation_gain(&Params { max_rgb: true, ..p }, scale);
            assert!((g - 1.0).abs() < 0.05, "max_rgb at {scale}: NR's saturation change x{g}");
        }
        // The per-channel shoulder is what amplifies it (the cause of the oversaturated picture).
        let g = saturation_gain(&p, 0.9);
        assert!(g > 1.3, "per channel at 0.9: x{g}");
    }

    #[test]
    fn hdr_bridge_runs_only_when_asked_with_an_hdr10_picture() {
        assert!(wanted(true, true, true));
        assert!(!wanted(false, true, true), "option off: as before");
        assert!(!wanted(true, false, true), "SDR swap chain");
        assert!(!wanted(true, true, false), "8-bit picture");
    }

    #[test]
    fn hdr_bridge_white_point_leaves_room_for_the_fade() {
        let p = Params::new(203.0, 200.0);
        assert!(p.white_rel > FADE_HI);
        assert!((Params::new(203.0, 1015.0).white_rel - 5.0).abs() < 1e-5);
    }

    #[test]
    fn hdr_bridge_f16_rounding() {
        assert_eq!(round_f16(1.0), 1.0);
        assert_eq!(round_f16(0.5), 0.5);
        // f16 has 10 mantissa bits: 1 + 2^-11 rounds to even (1.0), 1 + 3 * 2^-11 up to 1 + 2^-9.
        assert_eq!(round_f16(1.0 + 1.0 / 2048.0), 1.0);
        assert_eq!(round_f16(1.0 + 3.0 / 2048.0), 1.0 + 1.0 / 512.0);
    }
}
