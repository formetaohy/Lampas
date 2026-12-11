use lampas_core::{EventId, ObjectAllocator, ObjectId, ObjectKind};

#[test]
fn object_id_none_is_zero_and_flagged() {
    assert_eq!(ObjectId::NONE.raw(), 0);
    assert!(ObjectId::NONE.is_none());
    assert!(!ObjectId::from_raw(1).is_none());
}

#[test]
fn object_id_raw_round_trip_preserves_value_and_index() {
    for raw in [1_u32, 2, 65_535, u32::MAX] {
        let id = ObjectId::from_raw(raw);
        assert_eq!(id.raw(), raw);
        assert_eq!(id.index(), raw as usize);
    }
}

#[test]
fn object_id_ordering_matches_raw_ordering() {
    assert!(ObjectId::from_raw(1) < ObjectId::from_raw(2));
    assert_eq!(ObjectId::from_raw(7), ObjectId::from_raw(7));
    assert_ne!(ObjectId::from_raw(7), ObjectId::from_raw(8));
}

#[test]
fn object_id_display_prints_raw_value() {
    assert_eq!(ObjectId::NONE.to_string(), "0");
    assert_eq!(ObjectId::from_raw(42).to_string(), "42");
}

#[test]
fn event_id_raw_round_trip_and_display() {
    let event = EventId::from_raw(9);
    assert_eq!(event.raw(), 9);
    assert_eq!(event.index(), 9_usize);
    assert_eq!(event.to_string(), "9");
    assert!(EventId::from_raw(0) < event);
}

#[test]
fn object_allocator_starts_at_one_and_increments() {
    let mut allocator = ObjectAllocator::default();
    assert_eq!(allocator.allocate(), ObjectId::from_raw(1));
    assert_eq!(allocator.allocate(), ObjectId::from_raw(2));
    assert_eq!(allocator.allocate(), ObjectId::from_raw(3));
}

#[test]
fn object_allocator_never_yields_none() {
    let mut allocator = ObjectAllocator::default();
    for _ in 0..1_000 {
        assert!(!allocator.allocate().is_none());
    }
}

#[test]
fn object_kind_names_are_distinct_and_non_empty() {
    let kinds = [
        ObjectKind::Buffer,
        ObjectKind::BufferView,
        ObjectKind::Image,
        ObjectKind::ImageView,
        ObjectKind::Sampler,
        ObjectKind::Shader,
        ObjectKind::GraphicsPipeline,
        ObjectKind::ComputePipeline,
        ObjectKind::RenderPass,
        ObjectKind::Framebuffer,
        ObjectKind::DescriptorSetLayout,
        ObjectKind::PipelineLayout,
        ObjectKind::DescriptorSet,
        ObjectKind::Memory,
        ObjectKind::Semaphore,
        ObjectKind::Fence,
        ObjectKind::Event,
        ObjectKind::CommandPool,
        ObjectKind::CommandBuffer,
        ObjectKind::Swapchain,
        ObjectKind::QueryPool,
        ObjectKind::SamplerYcbcrConversion,
        ObjectKind::AccelerationStructure,
        ObjectKind::RayTracingPipeline,
        ObjectKind::ShaderObject,
    ];
    for (index, kind) in kinds.iter().enumerate() {
        assert!(!kind.name().is_empty());
        for other in &kinds[index + 1..] {
            assert_ne!(kind.name(), other.name());
        }
    }
}
