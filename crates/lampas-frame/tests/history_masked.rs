use lampas_core::ObjectId;
use lampas_frame::history::{Reading, Snapshot};
use lampas_image::{ImageAspect, PixelFormat, TexelWindow};

fn reading(byte: u8) -> Reading {
    let window = TexelWindow {
        aspect: ImageAspect::Color,
        pixel: [0, 0],
        element: [0, 0],
        element_bytes: 1,
        offset: [0, 0, 0],
        extent: [1, 1, 1],
        local: [0, 0],
    };
    Reading::of(
        ObjectId::from_raw(1),
        &[byte],
        PixelFormat::R8Unorm,
        ImageAspect::Color,
        window,
    )
    .unwrap()
}

#[test]
fn masked_change_broadcasts_a_single_after_sample_over_every_before_sample() {
    let before = Snapshot::of(Some(reading(200)), vec![reading(200), reading(100)]);
    let after = Snapshot::of(Some(reading(200)), Vec::new());
    let change = before.masked_change(&after, None);
    assert!(!change.complete);
    assert!(change.changed());
    assert_eq!(change.written_mask(), Some(0b10));
    assert!(before.differs(&after));
}

#[test]
fn masked_change_broadcasts_a_single_before_sample_over_every_after_sample() {
    let before = Snapshot::of(Some(reading(200)), Vec::new());
    let after = Snapshot::of(Some(reading(200)), vec![reading(200), reading(100)]);
    let change = before.masked_change(&after, None);
    assert!(!change.complete);
    assert!(change.changed());
    assert_eq!(change.written_mask(), Some(0b10));
}

#[test]
fn masked_change_of_equal_samples_is_complete_and_unchanged() {
    let before = Snapshot::of(Some(reading(200)), vec![reading(200), reading(100)]);
    let after = Snapshot::of(Some(reading(200)), vec![reading(200), reading(100)]);
    let change = before.masked_change(&after, None);
    assert!(change.complete);
    assert!(!change.changed());
}
