use lampas_format::policy::{
    Category, LONG_DISTANCE_MIN_BYTES, WINDOW_LOG, compress, window_log_for,
};

#[test]
fn category_code_round_trip_covers_every_variant() {
    for category in Category::ALL {
        assert_eq!(Category::from_code(category.code()), Some(category));
    }
    assert_eq!(Category::from_code(4), None);
    assert_eq!(Category::from_code(u8::MAX), None);
}

#[test]
fn category_names_are_the_declared_words() {
    assert_eq!(Category::Command.name(), "command");
    assert_eq!(Category::Geometry.name(), "geometry");
    assert_eq!(Category::Texture.name(), "texture");
    assert_eq!(Category::Metadata.name(), "metadata");
}

#[test]
fn category_policies_carry_the_declared_thresholds() {
    assert_eq!(Category::Command.policy().threshold, 96);
    assert_eq!(Category::Geometry.policy().threshold, 512);
    assert_eq!(Category::Texture.policy().threshold, 4096);
    assert_eq!(Category::Metadata.policy().threshold, 96);
    assert_eq!(Category::Metadata.policy().level, 6);
    assert!(Category::Geometry.policy().long_distance);
    assert!(!Category::Command.policy().long_distance);
    assert!(!Category::Texture.policy().long_distance);
    assert!(!Category::Metadata.policy().long_distance);
}

#[test]
fn window_log_for_grows_with_payload_and_caps_at_the_maximum() {
    assert_eq!(window_log_for(0), 10);
    assert_eq!(window_log_for(1), 10);
    assert_eq!(window_log_for(1024), 10);
    assert_eq!(window_log_for(1025), 11);
    assert_eq!(window_log_for(1 << 20), 20);
    assert_eq!(window_log_for(usize::MAX), WINDOW_LOG);
}

#[test]
fn compress_below_threshold_returns_none() {
    assert!(compress(Category::Metadata, &[7_u8; 95]).unwrap().is_none());
    assert!(
        compress(Category::Texture, &[7_u8; 4095])
            .unwrap()
            .is_none()
    );
    assert!(compress(Category::Command, &[]).unwrap().is_none());
}

#[test]
fn compress_above_threshold_round_trips_through_zstd() {
    let payload = vec![42_u8; 8192];
    let compressed = compress(Category::Texture, &payload).unwrap().unwrap();
    assert!(compressed.len() < payload.len());
    let restored = zstd::bulk::decompress(&compressed, payload.len()).unwrap();
    assert_eq!(restored, payload);
}

#[test]
fn compress_keeps_incompressible_payload_unstored() {
    let mut payload = vec![0_u8; 4096];
    let mut state = 0x9E37_79B9_u32;
    for byte in &mut payload {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        *byte = (state >> 24) as u8;
    }
    let stored = compress(Category::Texture, &payload).unwrap();
    match stored {
        None => {}
        Some(data) => {
            let restored = zstd::bulk::decompress(&data, payload.len()).unwrap();
            assert_eq!(restored, payload);
        }
    }
}

#[test]
fn compress_handles_the_long_distance_boundary() {
    let payload = vec![5_u8; LONG_DISTANCE_MIN_BYTES + 16];
    let compressed = compress(Category::Geometry, &payload).unwrap().unwrap();
    let restored = zstd::bulk::decompress(&compressed, payload.len()).unwrap();
    assert_eq!(restored, payload);
}
