The per-cell probe reference images are those of Vello 0.4.0, except for `probe_blurred_rounded_rect`,
the only cell that is drawn differently here. In order to regenerate that one, and no other, please run
`cargo test -p vello_cpu --features png -- --ignored regenerate_probe_reference`.
