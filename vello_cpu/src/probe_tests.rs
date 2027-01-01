// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! The references of the probe with which `vello_gpu` looks whether a GPU draws right. If they are
//! not what the shaders are meant to draw, no GPU is good enough, and the web viewer uses none.

use crate::kurbo::{Affine, BezPath, Rect};
use crate::peniko::BlendMode;
use crate::{Pixmap, RenderContext, Resources};
use alloc::sync::Arc;
use vello_common::color::palette::css::WHITE;
use vello_common::filter_effects::Filter;
use vello_common::paint::{ImageSource, PaintType};
use vello_common::probe::{
    ALL_PROBE_ELEMENTS, Probe, ProbeFeature, ProbeRenderer, canvas_size, draw_scene,
    probe_image_pixmap,
};

struct Cpu(RenderContext);

impl ProbeRenderer for Cpu {
    fn set_transform(&mut self, transform: Affine) {
        self.0.set_transform(transform);
    }

    fn set_paint(&mut self, paint: PaintType) {
        self.0.set_paint(paint);
    }

    fn fill_path(&mut self, path: &BezPath) {
        self.0.fill_path(path);
    }

    fn fill_rect(&mut self, rect: &Rect) {
        self.0.fill_rect(rect);
    }

    fn fill_blurred_rounded_rect(&mut self, rect: &Rect, radius: f32, std_dev: f32) {
        self.0.fill_blurred_rounded_rect(rect, radius, std_dev);
    }

    fn push_layer(&mut self, blend_mode: Option<BlendMode>, opacity: Option<f32>) {
        self.0.push_layer(None, blend_mode, opacity, None, None);
    }

    fn push_filter_layer(&mut self, filter: Filter) {
        self.0.push_filter_layer(filter);
    }

    fn pop_layer(&mut self) {
        self.0.pop_layer();
    }

    fn set_paint_transform(&mut self, paint_transform: Affine) {
        self.0.set_paint_transform(paint_transform);
    }

    fn reset_paint_transform(&mut self) {
        self.0.reset_paint_transform();
    }
}

fn drawn(elements: &[ProbeFeature]) -> Pixmap {
    let (width, height) = canvas_size(elements);
    let mut cpu = Cpu(RenderContext::new(width, height));
    // The GPU's target is white.
    cpu.0.set_paint(WHITE);
    let all = Rect::new(0.0, 0.0, f64::from(width), f64::from(height));
    cpu.0.fill_rect(&all);
    let image = ImageSource::Pixmap(Arc::new(probe_image_pixmap()));
    draw_scene(&mut cpu, image, elements);
    cpu.0.flush();
    let mut pixmap = Pixmap::new(width, height);
    cpu.0.render(&mut pixmap, &mut Resources::new());
    pixmap
}

#[test]
fn the_probe_expects_what_is_drawn() {
    let probe = Probe::<()>::from_actual(drawn(ALL_PROBE_ELEMENTS), ALL_PROBE_ELEMENTS);
    if let Probe::Error(result) = &probe {
        let off = result.statistics.iter();
        let off = off.filter(|cell| cell.different_pixel_count > 0);
        panic!("{:?}", off.collect::<alloc::vec::Vec<_>>());
    }
    assert!(probe.is_success());
}

/// Of the cell whose formula is not upstream's.
#[cfg(feature = "png")]
#[test]
#[ignore = "writes the references"]
fn regenerate_probe_reference() {
    use vello_common::peniko::ImageAlphaType;

    let assets = concat!(env!("CARGO_MANIFEST_DIR"), "/../vello_common/assets");
    let pixmap = drawn(&[ProbeFeature::BlurredRoundedRect]);
    let name = alloc::format!("{assets}/probe_blurred_rounded_rect");
    let png = pixmap.clone().into_png().unwrap();
    std::fs::write(alloc::format!("{name}.png"), png).unwrap();
    let rgba = pixmap.take_rgba8(ImageAlphaType::Alpha);
    std::fs::write(alloc::format!("{name}.rgba"), rgba).unwrap();
}
