// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Drawing blurred, rounded rectangles, as `vello_common::blurred_rounded_rect` describes.

use crate::fine::{NumericVec, PosExt, ShaderResultF32};
use crate::kurbo::{Point, Vec2};
use fearless_simd_macros::simd;
use vello_common::blurred_rounded_rect::{Quadrature, Sliver};
use vello_common::encode::EncodedBlurredRoundedRectangle;
use vello_common::fearless_simd::{Simd, SimdBase, SimdFloat, f32x8, u8x16};

#[cfg(not(feature = "std"))]
use vello_common::kurbo::common::FloatFuncs as _;

#[derive(Debug)]
pub(crate) struct BlurredRoundedRectFiller<S: Simd> {
    r: f32x8<S>,
    g: f32x8<S>,
    b: f32x8<S>,
    a: f32x8<S>,
    invert: bool,
    alpha_calculator: AlphaCalculator<S>,
}

impl<S: Simd> BlurredRoundedRectFiller<S> {
    #[simd]
    pub(crate) fn new(
        simd: S,
        rect: &EncodedBlurredRoundedRectangle,
        start_x: f64,
        start_y: f64,
    ) -> Self {
        let start_pos = rect.transform * Point::new(start_x, start_y);
        let color_components = rect.color.as_premul_f32().components;
        let r = f32x8::splat(simd, color_components[0]);
        let g = f32x8::splat(simd, color_components[1]);
        let b = f32x8::splat(simd, color_components[2]);
        let a = f32x8::splat(simd, color_components[3]);
        let simd_rect = SimdRoundedBlurredRect::new(simd, rect);
        let alpha_calculator =
            AlphaCalculator::new(start_pos, rect.x_advance, rect.y_advance, simd_rect, simd);

        Self {
            alpha_calculator,
            r,
            g,
            b,
            a,
            invert: rect.invert,
        }
    }
}

impl<S: Simd> Iterator for BlurredRoundedRectFiller<S> {
    type Item = ShaderResultF32<S>;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        let mut next = self.alpha_calculator.next().unwrap();
        if self.invert {
            next = f32x8::splat(next.simd, 1.0) - next;
        }
        let r = self.r * next;
        let g = self.g * next;
        let b = self.b * next;
        let a = self.a * next;

        Some(ShaderResultF32 { r, g, b, a })
    }
}

impl<S: Simd> crate::fine::Painter for BlurredRoundedRectFiller<S> {
    fn paint_u8(mut self, buf: &mut [u8]) {
        self.a.simd.vectorize(
            #[inline(always)]
            || {
                for chunk in buf.as_chunks_mut::<64>().0 {
                    let first = self.next().unwrap();
                    let simd = first.r.simd;
                    let second = self.next().unwrap();

                    let r = u8x16::from_f32(simd, simd.combine_f32x8(first.r, second.r));
                    let g = u8x16::from_f32(simd, simd.combine_f32x8(first.g, second.g));
                    let b = u8x16::from_f32(simd, simd.combine_f32x8(first.b, second.b));
                    let a = u8x16::from_f32(simd, simd.combine_f32x8(first.a, second.a));

                    simd.store_four_interleaved_u8x16(
                        [r, g, b, a],
                        (&mut chunk[..]).try_into().unwrap(),
                    );
                }
            },
        );
    }

    fn paint_f32(mut self, buf: &mut [f32]) {
        self.a.simd.vectorize(
            #[inline(always)]
            || {
                for chunk in buf.as_chunks_mut::<32>().0 {
                    let [c1, c2] = self.next().unwrap().get();
                    c1[0]
                        .simd
                        .store_four_interleaved_f32x4(c1, (&mut chunk[..16]).try_into().unwrap());
                    c2[0]
                        .simd
                        .store_four_interleaved_f32x4(c2, (&mut chunk[16..]).try_into().unwrap());
                }
            },
        );
    }
}

#[derive(Debug)]
struct AlphaCalculator<S: Simd> {
    cur_pos: Point,
    x_advance: Vec2,
    y_advance: Vec2,
    r: SimdRoundedBlurredRect<S>,
    simd: S,
}

impl<S: Simd> AlphaCalculator<S> {
    fn new(
        start_pos: Point,
        x_advance: Vec2,
        y_advance: Vec2,
        r: SimdRoundedBlurredRect<S>,
        simd: S,
    ) -> Self {
        Self {
            cur_pos: start_pos,
            x_advance,
            y_advance,
            r,
            simd,
        }
    }
}

impl<S: Simd> Iterator for AlphaCalculator<S> {
    type Item = f32x8<S>;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        let i = f32x8::splat_pos(
            self.simd,
            self.cur_pos.x as f32,
            self.x_advance.x as f32,
            self.y_advance.x as f32,
        );
        let j = f32x8::splat_pos(
            self.simd,
            self.cur_pos.y as f32,
            self.x_advance.y as f32,
            self.y_advance.y as f32,
        );
        let r = &self.r;

        let z = r.coverage(i - r.half_width, j - r.half_height);

        self.cur_pos += 2.0 * self.x_advance;

        Some(z)
    }
}

#[derive(Debug)]
struct SimdRoundedBlurredRect<S: Simd> {
    half_width: f32x8<S>,
    half_height: f32x8<S>,
    std_dev_inv: f32x8<S>,
    corners: [SimdCorner<S>; 4],
}

impl<S: Simd> SimdRoundedBlurredRect<S> {
    #[simd]
    fn new(s: S, encoded: &EncodedBlurredRoundedRectangle) -> Self {
        let half_width = 0.5 * encoded.width;
        let half_height = 0.5 * encoded.height;
        Self {
            half_width: f32x8::splat(s, half_width),
            half_height: f32x8::splat(s, half_height),
            std_dev_inv: f32x8::splat(s, encoded.std_dev_inv),
            // Clockwise from the top left.
            corners: [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map({
                let mut radii = encoded.radii.into_iter();
                move |(right, down)| {
                    let radius = radii.next().unwrap_or_default();
                    SimdCorner {
                        radius,
                        right: f32x8::splat(s, right),
                        down: f32x8::splat(s, down),
                        center_x: f32x8::splat(s, half_width - radius),
                        center_y: f32x8::splat(s, half_height - radius),
                        quadrature: Quadrature::new(radius * encoded.std_dev_inv),
                        sliver: encoded.sliver,
                        std_dev_inv: encoded.std_dev_inv,
                    }
                }
            }),
        }
    }

    /// How much there is of the blurred shape at a place that is `x` and `y` from its center.
    #[inline(always)]
    fn coverage(&self, x: f32x8<S>, y: f32x8<S>) -> f32x8<S> {
        let along = |half: f32x8<S>, at: f32x8<S>| {
            normal((half - at) * self.std_dev_inv) - normal((-half - at) * self.std_dev_inv)
        };
        let whole = along(self.half_width, x) * along(self.half_height, y);
        let round = self.corners.iter().filter(|corner| corner.radius > 0.0);
        round
            .fold(whole, |left, corner| {
                let x = x * corner.right - corner.center_x;
                let y = y * corner.down - corner.center_y;
                left - corner.missing(x, y, self.std_dev_inv) - corner.slivers(x, y)
            })
            .max(0.0)
    }
}

/// One round corner.
#[derive(Debug)]
struct SimdCorner<S: Simd> {
    radius: f32,
    /// The direction from the center of the rectangle, 1 or -1.
    right: f32x8<S>,
    down: f32x8<S>,
    /// The center of its arc, in that direction.
    center_x: f32x8<S>,
    center_y: f32x8<S>,
    quadrature: Quadrature,
    /// What it lacks besides, for a radius of 1.
    sliver: Sliver,
    std_dev_inv: f32,
}

impl<S: Simd> SimdCorner<S> {
    /// The blur of the two slivers that the corner lacks besides, at `x` and `y` from its center.
    #[inline(always)]
    fn slivers(&self, x: f32x8<S>, y: f32x8<S>) -> f32x8<S> {
        let simd = x.simd;
        let splat = |value| f32x8::splat(simd, value);
        if self.sliver.area <= 0.0 {
            return splat(0.0);
        }
        // In standard deviations.
        let scale = self.radius * self.std_dev_inv;
        let variance = 1.0 + self.sliver.variance * scale * scale;
        let (from_side, from_end) = (
            splat(scale) - x * self.std_dev_inv,
            splat(scale) - y * self.std_dev_inv,
        );
        let one = |along: f32x8<S>, inside: f32x8<S>| {
            let along = along - splat(self.sliver.along * scale);
            let inside = inside - splat(self.sliver.inside * scale);
            decay((along * along / splat(variance) + inside * inside) * 0.5)
        };
        let both = one(from_side, from_end) + one(from_end, from_side);
        both * (0.159_154_94 * self.sliver.area * scale * scale / variance.sqrt())
    }

    /// The blur of what the arc takes away from the rectangle, at `x` and `y` from its center.
    #[inline(always)]
    fn missing(&self, x: f32x8<S>, y: f32x8<S>, std_dev_inv: f32x8<S>) -> f32x8<S> {
        let simd = x.simd;
        let splat = |value| f32x8::splat(simd, value);
        let one = splat(1.0);
        let radius = splat(self.radius);
        // The integral is along `v`. The corner is the same with its axes swapped.
        let (u, v) = (x.max(y), x.min(y));
        let reach = splat(self.quadrature.reach) / std_dev_inv;
        // The arc is at `r (1 - t^2) / (1 + t^2)` across for `2 r t / (1 + t^2)` along.
        let limit = |v: f32x8<S>| {
            let sin = (v / radius).max(0.0).min(1.0);
            sin / (one + (one - sin * sin).max(0.0).sqrt())
        };
        let (from, to) = (limit(v - reach), limit(v + reach));
        let half = (to - from) * 0.5;
        if simd.all_false_mask32x8(simd.simd_gt_f32x8(half, splat(0.0))) {
            return splat(0.0);
        }
        let middle = (from + to) * 0.5;
        let side = normal((radius - u) * std_dev_inv);
        let mut sum = splat(0.0);
        for &[position, weight] in self.quadrature.samples {
            for t in [
                middle + half * splat(position),
                middle - half * splat(position),
            ] {
                let q = one / (one + t * t);
                let cos = (one - t * t) * q;
                let along = (radius * 2.0 * t * q - v) * std_dev_inv;
                let across = side - normal((radius * cos - u) * std_dev_inv);
                sum += splat(weight) * cos * q * decay(along * along * 0.5) * across;
            }
        }
        // One over the square root of 2 pi, times the 2 of `dv = 2 r cos / (1 + t^2) dt`.
        sum * half * radius * std_dev_inv * 0.797_884_6
    }
}

/// The normal distribution, but for the 0.5 that is in both terms of a difference.
#[inline(always)]
fn normal<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    f32x8::compute_erf7(x.simd, x * core::f32::consts::FRAC_1_SQRT_2) * 0.5
}

/// `exp(-x)` for `x` from 0. Beyond 5 it is only as good as nothing.
#[inline(always)]
fn decay<S: Simd>(x: f32x8<S>) -> f32x8<S> {
    let splat = |value| f32x8::splat(x.simd, value);
    // A series for an eighth of it.
    let e = x.min(16.0) * (-1.0 / 8.0);
    let p = splat(1.0 / 120.0).mul_add(e, splat(1.0 / 24.0));
    let p = p.mul_add(e, splat(1.0 / 6.0));
    let p = p.mul_add(e, splat(0.5));
    let p = p.mul_add(e, splat(1.0));
    let p = p.mul_add(e, splat(1.0));
    let p = p * p;
    let p = p * p;
    p * p
}

trait FloatExt<S: Simd> {
    // See https://raphlinus.github.io/audio/2018/09/05/sigmoid.html for a little
    // explanation of this approximation to the erf function.
    /// Approximate the erf function.
    fn compute_erf7(simd: S, x: Self) -> Self;
}

impl<S: Simd> FloatExt<S> for f32x8<S> {
    #[inline(always)]
    fn compute_erf7(simd: S, x: Self) -> Self {
        // Clamp `x`, because for large `x` the terms here become `inf`, causing the result to be 0 or
        // `NaN`. This clamping doesn't lose any information, because `erf(±10) ≈ 1` well within `f64`
        // machine precision, let alone `f32`.
        let x = x.max(Self::splat(simd, -10.0)).min(Self::splat(simd, 10.0));
        let x = x * Self::splat(simd, core::f32::consts::FRAC_2_SQRT_PI);
        let xx = x * x;
        let p1 = Self::splat(simd, 0.0104).mul_add(xx, Self::splat(simd, 0.03395));
        let p2 = p1.mul_add(xx, Self::splat(simd, 0.24295));
        let p3 = x * xx;
        let x = p2.mul_add(p3, x);
        let denom = x.mul_add(x, Self::splat(simd, 1.0)).sqrt();
        x / denom
    }
}

#[cfg(test)]
mod tests {
    use crate::kurbo::{Rect, RoundedRectRadii, Shape};
    use crate::peniko::color::palette::css::BLACK;
    use crate::{Pixmap, RenderContext, Resources};
    use alloc::vec::Vec;
    use core::f64::consts::{FRAC_PI_2, PI};
    use vello_common::blurred_rounded_rect::{BlurredCorners, Sliver};

    /// The error function, to many digits.
    fn erf(x: f64) -> f64 {
        let a = x.abs();
        let sum = if a < 3.0 {
            let (mut term, mut sum) = (a, a);
            for n in 1..80 {
                let n = f64::from(n);
                term *= -a * a / n;
                sum += term / (2.0 * n + 1.0);
            }
            sum * 2.0 / PI.sqrt()
        } else {
            let fraction = (1..60).rev().fold(0.0, |f, k| f64::from(k) / 2.0 / (a + f));
            1.0 - (-a * a).exp() / PI.sqrt() / (a + fraction)
        };
        sum.copysign(x)
    }

    /// How much of the plane left of `x` a blur of deviation `s` shows at 0.
    fn normal(x: f64, s: f64) -> f64 {
        0.5 * erf(x / s / 2.0_f64.sqrt())
    }

    /// The Gaussian blur of the shape at `x`, `y`, with the arcs of its corners in many steps.
    fn exact((width, height): (f64, f64), radii: [f64; 4], s: f64, (x, y): (f64, f64)) -> f64 {
        let along = |side: f64, at: f64| normal(side - at, s) - normal(-at, s);
        let mut sum = along(width, x) * along(height, y);
        let places = [
            (x, y),
            (width - x, y),
            (width - x, height - y),
            (x, height - y),
        ];
        for ((x, y), r) in places.into_iter().zip(radii) {
            let side = normal(x, s);
            // Finer than the blur.
            #[expect(clippy::cast_possible_truncation, reason = "a small number")]
            let steps = (12.0 * r / s).clamp(60.0, 3000.0) as u32;
            let step_width = FRAC_PI_2 / f64::from(steps);
            for step in 0..steps {
                let (sin, cos) = ((f64::from(step) + 0.5) * step_width).sin_cos();
                let from_side = (r - r * sin - y) / s;
                if from_side.abs() > 5.0 {
                    continue;
                }
                let bell = (-0.5 * from_side * from_side).exp() / (s * (2.0 * PI).sqrt());
                let missing = side - normal(x - (r - r * cos), s);
                sum -= bell * missing * r * cos * step_width;
            }
        }
        sum
    }

    /// Alpha of the pixels, up to 1 more on all sides than the blur reaches.
    fn drawn(
        size: (f64, f64),
        corners: impl Into<BlurredCorners>,
        s: f64,
        invert: bool,
    ) -> (Vec<u8>, u16, f64) {
        let reach = (3.0 * s).ceil() + 1.0;
        let area = Rect::new(0.0, 0.0, size.0 + 2.0 * reach, size.1 + 2.0 * reach);
        #[expect(clippy::cast_possible_truncation, reason = "small whole numbers")]
        let (width, height, std_dev) = (area.x1 as u16, area.y1 as u16, s as f32);
        let mut context = RenderContext::new(width, height);
        context.set_paint(BLACK);
        let rect = Rect::from_origin_size((reach, reach), size);
        context.fill_blurred_rounded_rect_in(&area.to_path(0.1), &rect, corners, std_dev, invert);
        context.flush();
        let mut pixmap = Pixmap::new(width, height);
        context.render(&mut pixmap, &mut Resources::new());
        let alpha = pixmap.data().iter().map(|pixel| pixel.a).collect();
        (alpha, width, reach)
    }

    #[test]
    fn a_computed_blur_is_the_gaussian_of_the_shape() {
        let cases: [((f64, f64), [f64; 4]); 9] = [
            ((60.0, 60.0), [30.0; 4]),
            ((60.0, 60.0), [0.0; 4]),
            ((90.0, 40.0), [20.0; 4]),
            ((40.0, 90.0), [8.0; 4]),
            ((200.0, 24.0), [12.0; 4]),
            ((90.0, 70.0), [24.0, 24.0, 0.0, 0.0]),
            ((90.0, 70.0), [70.0, 0.0, 0.0, 0.0]),
            ((90.0, 70.0), [2.0, 40.0, 10.0, 25.0]),
            ((300.0, 300.0), [150.0; 4]),
        ];
        for (size, radii) in cases {
            let [a, b, c, d] = radii;
            let corners = RoundedRectRadii::new(a, b, c, d);
            for s in [0.7, 1.5, 3.0, 5.0, 8.0, 14.0, 30.0, 70.0] {
                let (alpha, width, from) = drawn(size, corners, s, false);
                let (inverse, ..) = drawn(size, corners, s, true);
                let mut most = 0.0_f64;
                // Not every pixel of the large ones.
                for i in (0..alpha.len()).step_by((alpha.len() / 1500) | 1) {
                    let (row, column) = (i / usize::from(width), i % usize::from(width));
                    let place = (column as f64 + 0.5 - from, row as f64 + 0.5 - from);
                    let is = 255.0 * exact(size, radii, s, place);
                    most = most.max((f64::from(alpha[i]) - is).abs());
                    let both = u16::from(alpha[i]) + u16::from(inverse[i]);
                    assert!((254..=256).contains(&both), "{both} together");
                }
                // Half of it is for whole numbers.
                assert!(
                    most < 2.0,
                    "{size:?} {radii:?} blurred by {s}: off by {most}"
                );
            }
        }
    }

    #[test]
    fn what_a_corner_lacks_besides_its_arc_is_not_there() {
        // A strip along each edge next to the corner, 1 wide and as long as the second number.
        let (size, radii, from, long) = ((90.0, 70.0), [30.0, 0.0, 15.0, 30.0], 22.0, 16.0);
        let corners = BlurredCorners {
            radii: RoundedRectRadii::new(30.0, 0.0, 15.0, 30.0),
            sliver: Sliver {
                area: 16.0,
                along: 30.0,
                inside: 0.5,
                variance: 16.0 * 16.0 / 12.0,
            },
        };
        for s in [5.0, 9.0, 20.0] {
            let (alpha, width, reach) = drawn(size, corners, s, false);
            let between = |from: f64, to: f64, at: f64| normal(to - at, s) - normal(from - at, s);
            let strips = |x: f64, y: f64, k: f64| {
                let (from, to) = (from * k, (from + long) * k);
                between(from, to, x) * between(0.0, k, y)
                    + between(from, to, y) * between(0.0, k, x)
            };
            let (mut most, mut without) = (0.0_f64, 0.0_f64);
            for i in (0..alpha.len()).step_by(7) {
                let (row, column) = (i / usize::from(width), i % usize::from(width));
                let (x, y) = (column as f64 + 0.5 - reach, row as f64 + 0.5 - reach);
                let round = exact(size, radii, s, (x, y));
                let is = round
                    - strips(x, y, 1.0)
                    - strips(size.0 - x, size.1 - y, 0.5)
                    - strips(x, size.1 - y, 1.0);
                most = most.max((f64::from(alpha[i]) - 255.0 * is).abs());
                without = without.max(255.0 * (round - is));
            }
            assert!(most < 2.0, "blurred by {s}: off by {most} of {without}");
            assert!(without > 3.0, "{without}");
        }
    }

    #[test]
    fn without_a_deviation_the_shape_is_sharp() {
        let cases: [((f64, f64), [f64; 4]); 4] = [
            ((120.0, 90.0), [40.0; 4]),
            ((90.0, 90.0), [45.0; 4]),
            ((120.4, 90.7), [2.0, 60.0, 10.0, 25.0]),
            ((900.0, 700.0), [350.0; 4]),
        ];
        for (size, radii) in cases {
            let [a, b, c, d] = radii;
            let corners = RoundedRectRadii::new(a, b, c, d);
            for s in [0.0, 1e-5, 1e-4, 1e-3] {
                let (alpha, width, from) = drawn(size, corners, s, false);
                for (i, alpha) in alpha.into_iter().enumerate() {
                    let (row, column) = (i / usize::from(width), i % usize::from(width));
                    let (x, y) = (column as f64 + 0.5 - from, row as f64 + 0.5 - from);
                    let (right, down) = (x > size.0 / 2.0, y > size.1 / 2.0);
                    let r = match (right, down) {
                        (false, false) => a,
                        (true, false) => b,
                        (true, true) => c,
                        (false, true) => d,
                    };
                    // From the center of the arc, or from the edges where there is none.
                    let across = r - if right { size.0 - x } else { x };
                    let along = r - if down { size.1 - y } else { y };
                    let outside = if across > 0.0 && along > 0.0 {
                        across.hypot(along) - r
                    } else {
                        across.max(along) - r
                    };
                    if outside.abs() > 1.0 {
                        let is = if outside > 0.0 { 0 } else { 255_u8 };
                        assert!(
                            alpha.abs_diff(is) <= 3,
                            "{size:?} {radii:?} blurred by {s}: {alpha} and not {is} at {x}, {y}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn corners_have_room_beside_each_other() {
        let (whole, ..) = drawn((60.0, 40.0), 20.0, 4.0, false);
        let (large, ..) = drawn((60.0, 40.0), 500.0, 4.0, false);
        assert_eq!(whole, large, "as in CSS");
    }
}
