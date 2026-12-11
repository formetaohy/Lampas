use lampas_image::ClearValue;

#[test]
fn zero_clear_is_transparent_black_float() {
    assert_eq!(ClearValue::ZERO, ClearValue::Float([0.0, 0.0, 0.0, 0.0]));
    assert_eq!(ClearValue::default(), ClearValue::ZERO);
    assert_eq!(ClearValue::ZERO.color(), Some([0.0, 0.0, 0.0, 0.0]));
    assert_eq!(ClearValue::ZERO.depth(), None);
    assert_eq!(ClearValue::ZERO.stencil(), None);
}

#[test]
fn float_color_converts_to_f64_components() {
    let value = ClearValue::Float([0.25, -1.5, 3.75, 1.0]);
    assert_eq!(value.color(), Some([0.25, -1.5, 3.75, 1.0]));
    assert_eq!(value.depth(), None);
    assert_eq!(value.stencil(), None);
}

#[test]
fn uint_color_converts_to_f64_components() {
    let value = ClearValue::Uint([0, 7, 65_535, 1_000_000]);
    assert_eq!(value.color(), Some([0.0, 7.0, 65_535.0, 1_000_000.0]));
    assert_eq!(value.depth(), None);
    assert_eq!(value.stencil(), None);
}

#[test]
fn sint_color_converts_to_f64_components() {
    let value = ClearValue::Sint([-2_147_483_648, -1, 0, 2_147_483_647]);
    assert_eq!(
        value.color(),
        Some([-2_147_483_648.0, -1.0, 0.0, 2_147_483_647.0])
    );
    assert_eq!(value.depth(), None);
    assert_eq!(value.stencil(), None);
}

#[test]
fn depth_stencil_exposes_depth_and_stencil_only() {
    let value = ClearValue::DepthStencil {
        depth: 0.625,
        stencil: 171,
    };
    assert_eq!(value.color(), None);
    assert_eq!(value.depth(), Some(0.625));
    assert_eq!(value.stencil(), Some(171));
}

#[test]
fn summary_formats_float_clear() {
    let value = ClearValue::Float([0.25, -1.5, 3.75, 1.0]);
    assert_eq!(value.summary(), "(0.2500, -1.5000, 3.7500, 1.0000)");
}

#[test]
fn summary_formats_uint_clear() {
    let value = ClearValue::Uint([1, 2, 3, 4]);
    assert_eq!(value.summary(), "(1, 2, 3, 4)");
}

#[test]
fn summary_formats_sint_clear() {
    let value = ClearValue::Sint([-1, 0, 7, -9]);
    assert_eq!(value.summary(), "(-1, 0, 7, -9)");
}

#[test]
fn summary_formats_depth_stencil_clear() {
    let value = ClearValue::DepthStencil {
        depth: 0.5,
        stencil: 128,
    };
    assert_eq!(value.summary(), "depth 0.5000 stencil 128");
}
