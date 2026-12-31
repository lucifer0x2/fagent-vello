// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Shared encoded blurred rounded rectangle accessors and evaluation, which
//! `vello_common::blurred_rounded_rect` describes. Keep the samples and limits in sync with it.

import package::helpers::paint::{PAINT_TEXTURE_INDEX_MASK, load_encoded_paint_texel};

fn get_blurred_rounded_rect_sample_xy(
    scene_strip: vec2<u32>,
    corner: vec2<f32>,
    width: u32,
    height: u32,
) -> vec2<f32> {
    return vec2<f32>(
            f32(scene_strip.x) + corner.x * f32(width),
            f32(scene_strip.y) + corner.y * f32(height),
        );
}

fn sample_blurred_rounded_rect(
    encoded_paints_texture: texture_2d<u32>,
    tex_width_bits: u32,
    paint_and_rect_flag: u32,
    sample_xy: vec2<f32>,
) -> vec4<f32> {
    let paint_tex_idx = paint_and_rect_flag & PAINT_TEXTURE_INDEX_MASK;
    let texel0 = load_encoded_paint_texel(
            encoded_paints_texture,
            tex_width_bits,
            paint_tex_idx,
            0u,
        );
    let texel1 = load_encoded_paint_texel(
            encoded_paints_texture,
            tex_width_bits,
            paint_tex_idx,
            1u,
        );
    let texel2 = load_encoded_paint_texel(
            encoded_paints_texture,
            tex_width_bits,
            paint_tex_idx,
            2u,
        );
    let texel3 = load_encoded_paint_texel(
            encoded_paints_texture,
            tex_width_bits,
            paint_tex_idx,
            3u,
        );
    let texel4 = load_encoded_paint_texel(
            encoded_paints_texture,
            tex_width_bits,
            paint_tex_idx,
            4u,
        );
    return calculate_blurred_rounded_rect(sample_xy, texel0, texel1, texel2, texel3, texel4);
}

/// 2x2 linear part of the affine transform (columns [a,b] and [c,d]).
fn get_blurred_rounded_rect_transform(texel0: vec4<u32>) -> mat2x2<f32> {
    return mat2x2<f32>(
            vec2<f32>(bitcast<f32>(texel0.x), bitcast<f32>(texel0.y)),
            vec2<f32>(bitcast<f32>(texel0.z), bitcast<f32>(texel0.w)),
        );
}

/// Translation part of the affine transform [tx, ty].
fn get_blurred_rounded_rect_translate(texel1: vec4<u32>) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(texel1.x), bitcast<f32>(texel1.y));
}

/// Premultiplied rectangle color.
fn get_blurred_rounded_rect_color(texel1: vec4<u32>) -> vec4<f32> {
    return unpack4x8unorm(texel1.z);
}

/// Whether to paint the inverse (`1 - alpha`) of the blur coverage.
fn get_blurred_rounded_rect_invert(texel1: vec4<u32>) -> u32 {
    return texel1.w;
}

/// Half of the width, half of the height, and one over the standard deviation.
fn get_blurred_rounded_rect_params(texel2: vec4<u32>) -> vec3<f32> {
    return bitcast<vec3<f32>>(texel2.xyz);
}

/// Radii of the corners, clockwise from the top left.
fn get_blurred_rounded_rect_radii(texel3: vec4<u32>) -> vec4<f32> {
    return bitcast<vec4<f32>>(texel3);
}

/// What a corner with a radius of 1 lacks besides: area, middle along the edge and from it, variance.
fn get_blurred_rounded_rect_sliver(texel4: vec4<u32>) -> vec4<f32> {
    return bitcast<vec4<f32>>(texel4);
}

// Approximation to erf used by Vello Classic and vello_cpu.
fn erf7(x: vec2<f32>) -> vec2<f32> {
    let y = clamp(x * 1.1283791671, vec2<f32>(-100.0), vec2<f32>(100.0));
    let yy = y * y;
    let z = y + (0.24295 + (0.03395 + 0.0104 * yy) * yy) * (y * yy);
    return z / sqrt(1.0 + z * z);
}

// The normal distribution, but for the 0.5 that is in both terms of a difference.
fn normal(x: vec2<f32>) -> vec2<f32> {
    return 0.5 * erf7(0.7071067812 * x);
}

// Two samples of a corner's integral, at `t` on the arc. `at` is the place that is looked at from
// the center of the arc, and `side` what `normal` is at the straight edge.
fn blurred_corner_samples(
    t: vec2<f32>,
    radius: f32,
    at: vec2<f32>,
    side: f32,
    std_dev_inv: f32,
) -> f32 {
    let q = 1.0 / (1.0 + t * t);
    let cosine = (1.0 - t * t) * q;
    let along = (2.0 * radius * t * q - at.y) * std_dev_inv;
    let across = side - normal((radius * cosine - at.x) * std_dev_inv);
    return dot(cosine * q * exp(-0.5 * along * along), across);
}

// The blur of what a round corner takes away from the rectangle. `place` is seen from the center of
// the arc, in the direction of the corner.
fn blurred_corner(place: vec2<f32>, radius: f32, std_dev_inv: f32) -> f32 {
    if radius <= 0.0 {
        return 0.0;
    }
    // The integral is along the second axis. The corner is the same with its axes swapped.
    let at = vec2<f32>(max(place.x, place.y), min(place.x, place.y));
    let is_small = radius * std_dev_inv <= 2.0;
    let reach = select(2.8, 3.0, is_small) / std_dev_inv;
    // The arc is at `r (1 - t^2) / (1 + t^2)` across for `2 r t / (1 + t^2)` along.
    let sine = clamp(vec2<f32>(at.y - reach, at.y + reach) / radius, vec2<f32>(0.0), vec2<f32>(1.0));
    let ends = sine / (1.0 + sqrt(max(1.0 - sine * sine, vec2<f32>(0.0))));
    let half_length = 0.5 * (ends.y - ends.x);
    if half_length <= 0.0 || at.x < -reach {
        return 0.0;
    }
    let middle = 0.5 * (ends.x + ends.y);
    let side = normal(vec2<f32>((radius - at.x) * std_dev_inv)).x;
    let sides = vec2<f32>(half_length, -half_length);
    var sum = 0.0;
    if is_small {
        sum = 0.6521451549 * blurred_corner_samples(middle + 0.3399810436 * sides, radius, at, side, std_dev_inv)
            + 0.3478548451 * blurred_corner_samples(middle + 0.8611363116 * sides, radius, at, side, std_dev_inv);
    } else {
        sum = 0.3626837834 * blurred_corner_samples(middle + 0.1834346425 * sides, radius, at, side, std_dev_inv)
            + 0.3137066459 * blurred_corner_samples(middle + 0.5255324099 * sides, radius, at, side, std_dev_inv)
            + 0.2223810345 * blurred_corner_samples(middle + 0.7966664774 * sides, radius, at, side, std_dev_inv)
            + 0.1012285363 * blurred_corner_samples(middle + 0.9602898565 * sides, radius, at, side, std_dev_inv);
    }
    // One over the square root of 2 pi, times the 2 of `dv = 2 r cos / (1 + t^2) dt`.
    return 0.7978845608 * sum * half_length * radius * std_dev_inv;
}

// The blur of the two slivers that a corner with a radius of 1 lacks besides, scaled to `radius`.
fn blurred_slivers(place: vec2<f32>, radius: f32, sliver: vec4<f32>, std_dev_inv: f32) -> f32 {
    if radius <= 0.0 {
        return 0.0;
    }
    // In standard deviations.
    let scale = radius * std_dev_inv;
    let variance = 1.0 + sliver.w * scale * scale;
    // From the edges of the rectangle that meet in the corner.
    let from_edges = scale - place * std_dev_inv;
    let along = from_edges - sliver.y * scale;
    let inside = from_edges.yx - sliver.z * scale;
    let bells = exp(-0.5 * (along * along / variance + inside * inside));
    return 0.1591549431 * sliver.x * scale * scale / sqrt(variance) * (bells.x + bells.y);
}

// The convolution of a gaussian filter with a rounded rectangle.
fn calculate_blurred_rounded_rect(
    fragment_pos: vec2<f32>,
    texel0: vec4<u32>,
    texel1: vec4<u32>,
    texel2: vec4<u32>,
    texel3: vec4<u32>,
    texel4: vec4<u32>,
) -> vec4<f32> {
    let transform = get_blurred_rounded_rect_transform(texel0);
    let translate = get_blurred_rounded_rect_translate(texel1);
    let color = get_blurred_rounded_rect_color(texel1);
    let invert = get_blurred_rounded_rect_invert(texel1);
    let params = get_blurred_rounded_rect_params(texel2);
    let radii = get_blurred_rounded_rect_radii(texel3);
    let sliver = get_blurred_rounded_rect_sliver(texel4);
    let half_size = params.xy;
    let std_dev_inv = params.z;

    // From the center of the rectangle.
    let at = transform * fragment_pos + translate - half_size;
    let along = normal((half_size - at) * std_dev_inv) - normal((-half_size - at) * std_dev_inv);
    // From the center of each arc, in the direction of its corner.
    let top_left = -at - half_size + radii.x;
    let top_right = vec2<f32>(at.x, -at.y) - half_size + radii.y;
    let bottom_right = at - half_size + radii.z;
    let bottom_left = vec2<f32>(-at.x, at.y) - half_size + radii.w;
    var missing = blurred_corner(top_left, radii.x, std_dev_inv)
        + blurred_corner(top_right, radii.y, std_dev_inv)
        + blurred_corner(bottom_right, radii.z, std_dev_inv)
        + blurred_corner(bottom_left, radii.w, std_dev_inv);
    if sliver.x > 0.0 {
        missing += blurred_slivers(top_left, radii.x, sliver, std_dev_inv)
            + blurred_slivers(top_right, radii.y, sliver, std_dev_inv)
            + blurred_slivers(bottom_right, radii.z, sliver, std_dev_inv)
            + blurred_slivers(bottom_left, radii.w, sliver, std_dev_inv);
    }
    let blur_coverage = max(along.x * along.y - missing, 0.0);

    // Invert alpha when `invert` flag is set
    let blur_alpha = select(blur_coverage, 1.0 - blur_coverage, invert != 0u);

    return color * blur_alpha;
}
