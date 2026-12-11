use lampas_format::policy::Category;
use lampas_format::stream::StreamStats;
use lampas_format::{CaptureStats, Record, chunk_id};

#[test]
fn stats_account_increments_the_matching_category_counter() {
    let mut stats = StreamStats::default();
    stats.account(Category::Command, 100, 80, true);
    stats.account(Category::Geometry, 50, 50, false);
    stats.account(Category::Texture, 10, 8, false);
    stats.account(Category::Metadata, 4, 4, false);
    assert_eq!(stats.chunks, 4);
    assert_eq!(stats.raw_bytes, 164);
    assert_eq!(stats.stored_bytes, 142);
    assert_eq!(stats.compressed_chunks, 1);
    assert_eq!(stats.command_chunks, 1);
    assert_eq!(stats.geometry_chunks, 1);
    assert_eq!(stats.texture_chunks, 1);
    assert_eq!(stats.metadata_chunks, 1);
}

#[test]
fn stats_account_saturates_instead_of_overflowing() {
    let mut stats = StreamStats {
        chunks: u32::MAX,
        raw_bytes: u64::MAX,
        stored_bytes: u64::MAX,
        compressed_chunks: u64::MAX,
        command_chunks: u64::MAX,
        geometry_chunks: 0,
        texture_chunks: 0,
        metadata_chunks: 0,
    };
    stats.account(Category::Command, 1, 1, true);
    assert_eq!(stats.chunks, u32::MAX);
    assert_eq!(stats.raw_bytes, u64::MAX);
    assert_eq!(stats.stored_bytes, u64::MAX);
    assert_eq!(stats.compressed_chunks, u64::MAX);
}

#[test]
fn stats_merge_sums_every_counter() {
    let mut left = StreamStats::default();
    left.account(Category::Texture, 30, 20, true);
    let mut right = StreamStats::default();
    right.account(Category::Texture, 10, 5, false);
    right.account(Category::Metadata, 2, 2, false);
    left.merge(&right);
    assert_eq!(left.chunks, 3);
    assert_eq!(left.raw_bytes, 42);
    assert_eq!(left.stored_bytes, 27);
    assert_eq!(left.compressed_chunks, 1);
    assert_eq!(left.texture_chunks, 2);
    assert_eq!(left.metadata_chunks, 1);
}

#[test]
fn capture_stats_category_and_ratio_follow_the_stream() {
    let mut stream = StreamStats::default();
    stream.account(Category::Geometry, 200, 50, true);
    let stats = CaptureStats {
        api: lampas_core::GraphicsApi::Vulkan,
        chunks: 9,
        stream,
    };
    assert_eq!(stats.category(Category::Geometry), 1);
    assert_eq!(stats.ratio(), 0.25);

    let empty = CaptureStats {
        api: lampas_core::GraphicsApi::Metal,
        chunks: 0,
        stream: StreamStats::default(),
    };
    assert_eq!(empty.ratio(), 1.0);
}

#[test]
fn record_new_stores_id_category_and_payload() {
    let record = Record::new(chunk_id(b"WARN"), Category::Metadata, vec![1, 2, 3]);
    assert_eq!(record.id, chunk_id(b"WARN"));
    assert_eq!(record.category, Category::Metadata);
    assert_eq!(record.payload, vec![1, 2, 3]);
}
