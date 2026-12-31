# fagent-vello

The parts of [Vello](https://github.com/linebender/vello) that
[FAgent](https://github.com/lucifer0x2/FAgent) changes: `vello_gpu`, `vello_gpu_shaders`, `vello_cpu` and
`vello_common`, each from version 0.4.0 on crates.io (upstream commit
`b7e8f523b45c07a5edb806bb7241ef5afe34a882`, `Apache-2.0 OR MIT`). This is no release of Vello, and
Linebender has no part in it: use the crates on crates.io unless you build FAgent.

The history up to the first commit that adds `vello_gpu_shaders` was made in `vendor/` of FAgent, and
"task" numbers in it are FAgent's.

## Which side a problem is on

| What is wrong | Where to look |
| --- | --- |
| How a pixel of a color, gradient, image, computed blur or blend comes out | `vello_gpu_shaders/shaders/`; in exports and covers `vello_cpu/src/fine/` |
| A path that is lost, coarse or cut wrong; what a blur filter or gradient is given | `vello_common/src/` |
| Order, layers, passes, textures, memory of the GPU, strip threads | `vello_gpu/src/` |
| Which shapes, layers, shadows and pictures a design becomes; what a clip or a node with an effect needs | FAgent, `crates/paint-vello` |
| When the board is drawn, how much of it, at which zoom | FAgent, `crates/desktop/src/render`, `crates/engine-wasm` |

FAgent only tells Vello what to draw. If a small scene made with `vello_gpu::Scene` alone shows the
problem, it is on this side.

## What is different

### Computed blurs, in all of them

A shadow is a blurred box. Drawn through a filter it takes a layer that is larger than what is seen by
three deviations on every side, and far zoomed in that is most of the time of a frame. Upstream also
computes the blur of a rounded rectangle in the shader, without a layer, but only about: up to 22/255
off for an opaque one, with one radius for all corners and, in 0.4.0, for `std_dev / √2`.

Here it is within 1.5/255 of the Gaussian, for any size, radii and deviation. How is said in
`vello_common/src/blurred_rounded_rect.rs`; `blurred_rounded_rect.wesl` and `rounded_blurred_rect.rs` of
`vello_cpu` compute the same and have to be changed together. `fill_blurred_rounded_rect_in` takes
`BlurredCorners`: a radius for each corner, and what a corner that eases into its edges lacks of an arc.
The deviation is the one that is given, as in 0.5.0 (linebender/vello#2062).

### `vello_gpu`

The desktop app draws the board anew for every zoom step. Turning about 23,500 glyph outlines into
sparse strips took most of that time, all of it on the UI thread. `vello_cpu` can do this on several
threads, `vello_gpu` cannot (0.5.0 neither). Most of what is different is for native callers that turn
on the feature `multithreading`. Without it, as in the web viewer, scenes are recorded the way upstream
does, but for the bounds of paths, and for the boxes and blurs that `src/boxes.rs` makes rectangles of.

| Where | What |
| --- | --- |
| `src/parallel/` | New. Batches of commands, the threads that generate their strips and those of the clips around them, and the join in recording order, with tests. |
| `src/path_run.rs` | New. `PathRun`: paths that are drawn together (a line of text), placed by whichever thread generates them. |
| `src/boxes.rs` | New. Finds the straight part of a box with round corners, and rectangles in the areas of computed blurs, and rounds what their sides cover as strips do, with tests. |
| `src/scene.rs` | Hands commands to `parallel` if there are threads. `fill_path` and `fill_blurred_rounded_rect_in` record those parts as rectangles, without strips, where they cover the same pixels. New: `set_strip_threads`, `strip_threads`, `strip_batches`, `flush`, `fill_path_run`, `coverage_bytes`, `recorded` (for tests). The paths of a run share one paint of any kind, encoded once. A recorded path knows its bounds, with and without threads. Upstream computes them later, and only for paths in layers, so for all others this is one more pass over their strips. |
| `src/render/common/scene_preparer.rs` | Refuses a scene that was not flushed. Remembers the layer size a scene needed. |
| `src/schedule/execute.rs` | With wgpu, the opaque strips and the first other ones of the target are drawn in one pass (`Backend::ONE_ROOT_PASS`), not in two. WebGL keeps upstream's order. |
| `src/schedule/round.rs`, `src/schedule/mod.rs` | `Rounds::root_draws` counts the rounds that draw into the target, for the one pass above. `texture_count` is visible to the renderer, for `layer_memory` below. |
| `src/render/wgpu/` | New: `Renderer::layer_memory` and `Renderer::release_layer_textures`. Upstream only grows layer textures, and frees them together with everything else (`reset_and_shrink`). A blend pass whose clips have no strips is left out (`passes/blend.rs`): wgpu panics for it, also upstream. New: `Renderer::create_transient_depth_texture_view`, a depth texture without memory where the GPU has such, and `Renderer::depth_memory` and `Renderer::release_depth_texture` for the one that takes its place in scenes with several passes over the target and something opaque there. Without that, a scene is drawn without depth. The last pass discards the depth. |
| `src/lib.rs`, `Cargo.toml` | The modules and the feature. The example, the development dependencies and one test that needs a font from upstream's repository are gone. |

### `vello_common`

A path with a nearly straight cubic could vanish as a whole, at some sizes and not at others: its
flattening divided by zero, and a path with a point that is not a number is left out. Glyphs of
OpenType fonts with cubic curves could get lost that way. Upstream fixed it in linebender/vello#2104,
which is in 0.5.0. The two lines of that fix, in `estimate_subdiv_simd` of `src/flatten_simd.rs`, are
all that is different besides the blurs. `vello_cpu` and `glifo` use this copy as well, so it is also what
FAgent's exports are drawn with.

### `vello_cpu` and `vello_gpu_shaders`

Only the blurs. The examples of `vello_cpu` and one test that needs a font from upstream's repository are
gone.

## Working on it

```sh
cargo test --release -p vello_gpu --features multithreading    # without it, those of `parallel` are left out
cargo test --release -p vello_common
cargo test --release -p vello_cpu
cargo test --release -p vello_gpu_shaders
```

These are upstream's unit tests and those of `parallel` and `boxes` in `vello_gpu`: scenes recorded with
and without threads are the same, commands, paints, strips and alphas, and boxes cover the same with and
without strips. Those of `rounded_blurred_rect.rs` in `vello_cpu` compare computed blurs with the integral. What needs a GPU is tested in FAgent, on whole boards: `cargo test -p fagent-desktop
--lib` (`strip_tests`, `box_tests`, `depth_tests`) and `cargo test --release -p fagent-paint-vello
--features gpu`, whose `backends` compare the GPU with `vello_cpu`.

FAgent takes these crates from here by commit, in `[patch.crates-io]` of its `Cargo.toml`. To try a
change before it is pushed, point it at a checkout next to it, and do not commit the `Cargo.lock` that
comes of it:

```sh
cargo test -p fagent-desktop --lib \
  --config 'patch.crates-io.vello_gpu.path="../fagent-vello/vello_gpu"' \
  --config 'patch.crates-io.vello_cpu.path="../fagent-vello/vello_cpu"' \
  --config 'patch.crates-io.vello_common.path="../fagent-vello/vello_common"' \
  --config 'patch.crates-io.vello_gpu_shaders.path="../fagent-vello/vello_gpu_shaders"'
```

Then push here first, and set the new `rev` in FAgent: in `Cargo.toml` and in
`spikes/native-icc-parity/Cargo.toml`.

Everything that is upstream's keeps upstream's formatting and lints. To see the difference to a
published crate:

```sh
crate=vello_gpu
curl -sL "https://static.crates.io/crates/$crate/$crate-0.4.0.crate" | tar xz -C "$TMPDIR"
diff -ru "$TMPDIR/$crate-0.4.0" "$crate"
```

## Moving to another version of Vello

Replace the directories with the new version in one commit, without examples and lock files, and apply
the differences above in the next ones. `glifo` has to be of the release that goes with it. That can change exported pixels, so it is a decision of its own: 0.5.0 clips filter layers, as those
of blurred shadows are, to what can reach the view (linebender/vello#2094), and 0.4.0 does not.

A part can go when upstream has it: `parallel` and `path_run` when `vello_gpu` generates strips on
several threads, `vello_common` with 0.5.0.

## License

[Apache 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), as Vello. The MIT notice has to be in every copy of a
program that contains these crates.
