// Copyright 2025 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Blurred, rounded rectangles.
//!
//! What a Gaussian makes of a rectangle is the product of two differences of the normal
//! distribution, one across and one down. A round corner takes something away from that: the blur of
//! the area between its arc and the corner of the rectangle. For each corner this is an integral
//! along one axis, of a Gaussian times a difference of the normal distribution, over the part of
//! the arc that is within reach. The axis is the one that the nearest part of the arc runs along,
//! so that both factors are smooth, and a few samples of a Gauss-Legendre quadrature are enough.
//!
//! A corner may lack more than an arc does, as one whose outline eases into the edges: two slivers,
//! one along each edge. They are much smaller than a blur that is worth computing, which shows no
//! more of them than their area, their middle and how far they spread along the edge.
//!
//! The result is within 1.5/255 of the blur of an opaque shape, for any size, radii and deviation;
//! `vello_cpu` tests this. Its painter and `blurred_rounded_rect.wesl` compute the same. A deviation
//! that is less than 1e-5 of the largest radius is drawn as that much.
use crate::color::{AlphaColor, Srgb};
use crate::kurbo::{Rect, RoundedRectRadii};

/// A blurred, rounded rectangle.
#[derive(Debug)]
pub struct BlurredRoundedRectangle {
    /// The base rectangle to use for the blur effect.
    pub rect: Rect,
    /// The color of the blurred rectangle.
    pub color: AlphaColor<Srgb>,
    /// The rounded rectangle's corners.
    pub corners: BlurredCorners,
    /// The standard deviation of the blur effect.
    pub std_dev: f32,
    /// Whether to paint the inverse (`1 - alpha`) of the blur coverage.
    ///
    /// When `true`, the paint is fully opaque outside the blurred rectangle and fades to
    /// transparent inside it. This is useful for implementing inset box shadows.
    pub invert: bool,
}

/// The corners of a [`BlurredRoundedRectangle`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BlurredCorners {
    /// Their radii. Where those along a side are longer than it, all of them are made smaller, as
    /// in CSS.
    pub radii: RoundedRectRadii,
    /// What the corner with the largest radius lacks besides. A smaller corner lacks the same,
    /// smaller by as much as its radius.
    pub sliver: Sliver,
}

impl From<RoundedRectRadii> for BlurredCorners {
    fn from(radii: RoundedRectRadii) -> Self {
        Self {
            radii,
            sliver: Sliver::default(),
        }
    }
}

impl From<f64> for BlurredCorners {
    fn from(radius: f64) -> Self {
        RoundedRectRadii::from_single_radius(radius).into()
    }
}

/// What lies between the arc of a corner and its outline further inside, along one of the two edges;
/// there is the same along the other one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sliver {
    /// Its area; 0 for a corner that is an arc.
    pub area: f32,
    /// The distance of its middle from the corner of the rectangle, along the edge.
    pub along: f32,
    /// The distance of its middle from the edge.
    pub inside: f32,
    /// The variance of its area along the edge.
    pub variance: f32,
}

/// How a corner's integral is computed.
#[derive(Clone, Copy, Debug)]
pub struct Quadrature {
    /// How far the Gaussian reaches, in standard deviations.
    pub reach: f32,
    /// The positions of half of the samples, between 0 and 1, and their weights. The others are on
    /// the other side of 0.
    pub samples: &'static [[f32; 2]],
}

impl Quadrature {
    /// For the corner of radius `radius` over the standard deviation.
    pub fn new(radius: f32) -> Self {
        if radius <= SMALL_CORNER {
            Self {
                reach: 3.0,
                samples: &[[0.339_981_05, 0.652_145_15], [0.861_136_3, 0.347_854_85]],
            }
        } else {
            Self {
                reach: 2.8,
                samples: &[
                    [0.183_434_64, 0.362_683_8],
                    [0.525_532_4, 0.313_706_64],
                    [0.796_666_5, 0.222_381_03],
                    [0.960_289_86, 0.101_228_54],
                ],
            }
        }
    }
}

/// Radius over the standard deviation, up to which fewer samples are enough.
const SMALL_CORNER: f32 = 2.0;

/// The radii of `corners`, clockwise from the top left, small enough for the sides of `width` by
/// `height`, and the sliver for a radius of 1.
pub(crate) fn fitted(corners: BlurredCorners, width: f64, height: f64) -> ([f32; 4], Sliver) {
    let BlurredCorners { radii, sliver } = corners;
    // An infinite one, or two whose sum is, would leave no radius at all. The bound is far beyond any
    // side.
    #[expect(clippy::manual_clamp, reason = "`clamp` keeps NaN, which is no radius")]
    let radii = [
        radii.top_left,
        radii.top_right,
        radii.bottom_right,
        radii.bottom_left,
    ]
    .map(|radius| radius.max(0.0).min(1e30));
    let sides = [width, height, width, height];
    let fit = (0..4).fold(1.0_f64, |fit, side| {
        let along = radii[side] + radii[(side + 1) % 4];
        if along > sides[side] {
            fit.min(sides[side] / along)
        } else {
            fit
        }
    });
    let largest = radii
        .iter()
        .fold(0.0, |most: f64, radius| most.max(*radius));
    #[expect(clippy::cast_possible_truncation, reason = "precise enough")]
    let one = if largest > 0.0 {
        largest.recip() as f32
    } else {
        0.0
    };
    let sliver = Sliver {
        area: sliver.area * one * one,
        along: sliver.along * one,
        inside: sliver.inside * one,
        variance: sliver.variance * one * one,
    };
    #[expect(clippy::cast_possible_truncation, reason = "precise enough")]
    let radii = radii.map(|radius| (radius * fit) as f32);
    (radii, sliver)
}

#[cfg(test)]
mod tests {
    use super::fitted;
    use crate::kurbo::RoundedRectRadii;

    fn radii(a: f64, b: f64, c: f64, d: f64) -> [f32; 4] {
        fitted(RoundedRectRadii::new(a, b, c, d).into(), 120.0, 90.0).0
    }

    #[test]
    fn an_infinite_radius_is_a_very_large_one() {
        for large in [1e9, 1e30, f64::from(f32::MAX), f64::MAX, f64::INFINITY] {
            assert_eq!(radii(large, large, large, large), [45.0; 4], "{large}");
            // The others are nothing beside it.
            let [one, others @ ..] = radii(large, 20.0, 0.0, 20.0);
            assert_eq!(one, 90.0, "{large}");
            assert!(others.iter().all(|r| (0.0..1e-5).contains(r)), "{others:?}");
        }
        assert_eq!(radii(f64::NAN, 20.0, -5.0, 20.0), [0.0, 20.0, 0.0, 20.0]);
        // Two along a side, one of them finite.
        assert_eq!(
            radii(f64::INFINITY, f64::MAX, 0.0, 0.0),
            [60.0, 60.0, 0.0, 0.0]
        );
    }
}
