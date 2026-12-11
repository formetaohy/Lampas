use lampas_core::GraphicsApi;

#[test]
fn graphics_api_code_round_trip_covers_every_variant() {
    for api in [
        GraphicsApi::Vulkan,
        GraphicsApi::Direct3D12,
        GraphicsApi::Metal,
        GraphicsApi::Direct3D11,
    ] {
        assert_eq!(GraphicsApi::from_code(api.code()), Some(api));
    }
}

#[test]
fn graphics_api_codes_are_the_declared_wire_values() {
    assert_eq!(GraphicsApi::Vulkan.code(), 0);
    assert_eq!(GraphicsApi::Direct3D12.code(), 1);
    assert_eq!(GraphicsApi::Metal.code(), 2);
    assert_eq!(GraphicsApi::Direct3D11.code(), 3);
}

#[test]
fn graphics_api_from_code_rejects_undeclared_codes() {
    assert_eq!(GraphicsApi::from_code(4), None);
    assert_eq!(GraphicsApi::from_code(u8::MAX), None);
}

#[test]
fn graphics_api_names_match_display() {
    assert_eq!(GraphicsApi::Vulkan.name(), "Vulkan");
    assert_eq!(GraphicsApi::Direct3D12.name(), "Direct3D 12");
    assert_eq!(GraphicsApi::Metal.name(), "Metal");
    assert_eq!(GraphicsApi::Direct3D11.name(), "Direct3D 11");
    for api in [
        GraphicsApi::Vulkan,
        GraphicsApi::Direct3D12,
        GraphicsApi::Metal,
        GraphicsApi::Direct3D11,
    ] {
        assert_eq!(api.to_string(), api.name());
    }
}
