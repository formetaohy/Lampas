use ash::vk::{self, Handle};
use lampas_core::{ObjectId, ObjectKind};
use lampas_model::vulkan::{
    CommandPool, DedicatedMemory, DescriptorBindingContent, DescriptorBufferLayout,
    DescriptorContent, DescriptorKind, DescriptorSet, DescriptorSetLayout, Memory, Object,
    QueryKind, Semaphore,
};

use crate::state::{self, AttachmentLayouts, ResourceEntry, tables};
use crate::translate;

const TRANSFER_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);
const IMAGE_TRANSFER_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::TRANSFER_SRC.as_raw() | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

fn handle_of<H: Handle>(handle: H) -> usize {
    handle.as_raw() as usize
}

fn buffer_memory_size(
    next: &crate::ffi::DeviceNext,
    device: vk::Device,
    buffer: vk::Buffer,
) -> u64 {
    let Some(query) = next.get_buffer_memory_requirements else {
        return 0;
    };
    let mut requirements = vk::MemoryRequirements::default();
    unsafe { query(device, buffer, &mut requirements) };
    requirements.size
}

fn image_memory_size(next: &crate::ffi::DeviceNext, device: vk::Device, image: vk::Image) -> u64 {
    let Some(query) = next.get_image_memory_requirements else {
        return 0;
    };
    let mut requirements = vk::MemoryRequirements::default();
    unsafe { query(device, image, &mut requirements) };
    requirements.size
}

fn with_usage<'a>(info: &vk::BufferCreateInfo<'a>) -> vk::BufferCreateInfo<'a> {
    let mut patched = *info;
    patched.usage |= TRANSFER_USAGE;
    patched
}

fn transient_attachment(usage: vk::ImageUsageFlags) -> bool {
    usage.contains(vk::ImageUsageFlags::TRANSIENT_ATTACHMENT)
}

fn attachment_image_info<'a>(
    image: &vk::FramebufferAttachmentImageInfo<'_>,
    format: u32,
    samples: u32,
    usage: vk::ImageUsageFlags,
) -> vk::ImageCreateInfo<'a> {
    vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::from_raw(format as i32))
        .extent(vk::Extent3D {
            width: image.width,
            height: image.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(image.layer_count.max(1))
        .samples(vk::SampleCountFlags::from_raw(samples))
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
}

fn safe_image_usage<'a>(
    device: vk::Device,
    info: &vk::ImageCreateInfo<'a>,
) -> vk::ImageCreateInfo<'a> {
    let mut patched = *info;
    if transient_attachment(patched.usage) {
        return patched;
    }
    let mut wanted = patched.usage | IMAGE_TRANSFER_USAGE;
    if patched.samples != vk::SampleCountFlags::TYPE_1 {
        wanted |= vk::ImageUsageFlags::SAMPLED;
    }
    patched.usage = if state::image_format_supports_shared(device, info, wanted) {
        wanted
    } else {
        patched.usage
    };
    if patched.samples != vk::SampleCountFlags::TYPE_1
        && patched.usage.contains(vk::ImageUsageFlags::SAMPLED)
    {
        patched.flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
    }
    patched
}

pub unsafe extern "system" fn create_buffer(
    device: vk::Device,
    create_info: *const vk::BufferCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    buffer: *mut vk::Buffer,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if create_info.is_null() || buffer.is_null() {
        return unsafe { (next.create_buffer)(device, create_info, allocator, buffer) };
    }
    let original = unsafe { *create_info };
    let patches = with_usage(&original);
    let capturing = state::tables().capturing();
    let patched = capturing && patches.usage != original.usage;
    let mut info = create_info;
    if patched {
        info = &patches;
    }
    let mut result = unsafe { (next.create_buffer)(device, info, allocator, buffer) };
    if !capturing {
        return result;
    }
    let mut used = patches;
    if patched && result != vk::Result::SUCCESS {
        result = unsafe { (next.create_buffer)(device, create_info, allocator, buffer) };
        used = original;
    }
    if result != vk::Result::SUCCESS {
        return result;
    }
    let readable = used.usage.contains(vk::BufferUsageFlags::TRANSFER_SRC);
    let created = unsafe { *buffer };
    let sparse = used.flags.contains(vk::BufferCreateFlags::SPARSE_BINDING);
    let object = Object::Buffer(translate::buffer(&used));
    let entry = ResourceEntry::Buffer {
        device: device.as_raw() as usize,
        size: used.size,
        sparse,
        readable,
        owner: crate::state::Ownership::of(used.sharing_mode),
    };
    state::register_object_shared(
        device,
        ObjectKind::Buffer,
        handle_of(created),
        object,
        entry,
    );
    if sparse && created != vk::Buffer::null() {
        state::probe_sparse_buffer_shared(device, created);
    }
    result
}

pub unsafe extern "system" fn destroy_buffer(
    device: vk::Device,
    buffer: vk::Buffer,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    {
        let _order = crate::order::submission_order();
        state::settle_handle(ObjectKind::Buffer, handle_of(buffer));
    }
    unsafe { (next.destroy_buffer)(device, buffer, allocator) };
    state::destroy_object_shared(ObjectKind::Buffer, handle_of(buffer));
}

fn tracked_layouts(
    mip_levels: u32,
    array_layers: u32,
    aspects: u32,
    layout: u32,
    joint_depth_stencil: bool,
) -> lampas_model::vulkan::SubresourceLayouts {
    match lampas_model::vulkan::SubresourceLayouts::new(
        mip_levels,
        array_layers,
        aspects,
        layout,
        joint_depth_stencil,
    ) {
        Ok(layouts) => layouts,
        Err(error) => {
            state::blocker_now(format!(
                "the captured image declares {mip_levels} mip levels and {array_layers} array layers, which the capture format rejects ({error}), so its layout tracking is incomplete and replay refuses this capture"
            ));
            lampas_model::vulkan::SubresourceLayouts::new(
                1,
                1,
                aspects,
                layout,
                joint_depth_stencil,
            )
            .expect("single subresource layout always fits")
        }
    }
}

pub unsafe extern "system" fn create_image(
    device: vk::Device,
    create_info: *const vk::ImageCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    image: *mut vk::Image,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if create_info.is_null() || image.is_null() {
        return unsafe { (next.create_image)(device, create_info, allocator, image) };
    }
    let original = unsafe { *create_info };
    let capturing = state::tables().capturing();
    let patches = if capturing {
        safe_image_usage(device, &original)
    } else {
        original
    };
    let patched = capturing && patches.usage != original.usage;
    let mut info = create_info;
    if patched {
        info = &patches;
    }
    let mut result = unsafe { (next.create_image)(device, info, allocator, image) };
    if !capturing {
        return result;
    }
    let mut used = patches;
    if patched && result != vk::Result::SUCCESS {
        result = unsafe { (next.create_image)(device, create_info, allocator, image) };
        used = original;
    }
    if result != vk::Result::SUCCESS {
        return result;
    }
    let created = unsafe { *image };
    let readable = used.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC);
    let pixel_format = translate::pixel_format(used.format);
    let aspects = pixel_format.map_or(lampas_model::vulkan::layout::ALL_ASPECTS, |format| {
        lampas_model::vulkan::layout::aspect_mask(format)
    });
    let joint = state::device_features_shared(device)
        .is_some_and(|features| !features.separate_depth_stencil_layouts)
        && pixel_format.is_some_and(lampas_image::PixelFormat::combines_depth_stencil);
    let sparse = used.flags.contains(vk::ImageCreateFlags::SPARSE_BINDING);
    let entry = ResourceEntry::Image {
        device: device.as_raw() as usize,
        format: used.format.as_raw() as u32,
        pixel_format,
        extent: [used.extent.width, used.extent.height, used.extent.depth],
        mip_levels: used.mip_levels,
        array_layers: used.array_layers,
        samples: used.samples.as_raw(),
        usage: used.usage.as_raw(),
        linear: used.tiling == vk::ImageTiling::LINEAR,
        sparse,
        layouts: tracked_layouts(
            used.mip_levels,
            used.array_layers,
            aspects,
            used.initial_layout.as_raw() as u32,
            joint,
        ),
        swapchain: false,
        readable,
        sampled: used.usage.contains(vk::ImageUsageFlags::SAMPLED),
        mutable: used.flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT),
        owner: crate::state::Ownership::of(used.sharing_mode),
    };
    state::register_object_shared(
        device,
        ObjectKind::Image,
        handle_of(created),
        Object::Image(translate::image(&used)),
        entry,
    );
    if sparse && created != vk::Image::null() {
        state::probe_sparse_image_shared(device, created);
    }
    result
}

pub unsafe extern "system" fn destroy_image(
    device: vk::Device,
    image: vk::Image,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    {
        let _order = crate::order::submission_order();
        state::settle_handle(ObjectKind::Image, handle_of(image));
    }
    unsafe { (next.destroy_image)(device, image, allocator) };
    state::destroy_object_shared(ObjectKind::Image, handle_of(image));
}

pub unsafe extern "system" fn create_image_view(
    device: vk::Device,
    create_info: *const vk::ImageViewCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    image_view: *mut vk::ImageView,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_image_view)(device, create_info, allocator, image_view) };
    if result != vk::Result::SUCCESS || image_view.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let info = unsafe { &*create_info };
    let object = Object::ImageView(translate::image_view(info));
    let image = match &object {
        Object::ImageView(view) => view.image,
        _ => lampas_core::ObjectId::NONE,
    };
    state::register_object_shared(
        device,
        ObjectKind::ImageView,
        handle_of(unsafe { *image_view }),
        object,
        ResourceEntry::View { image },
    );
    result
}

pub unsafe extern "system" fn destroy_image_view(
    device: vk::Device,
    image_view: vk::ImageView,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_image_view)(device, image_view, allocator) };
    state::destroy_object_shared(ObjectKind::ImageView, handle_of(image_view));
}

pub unsafe extern "system" fn create_buffer_view(
    device: vk::Device,
    create_info: *const vk::BufferViewCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    buffer_view: *mut vk::BufferView,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_buffer_view)(device, create_info, allocator, buffer_view) };
    if result != vk::Result::SUCCESS || buffer_view.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let info = unsafe { &*create_info };
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(info.buffer));
    let object = Object::BufferView(translate::buffer_view(info, buffer));
    state::register_object_shared(
        device,
        ObjectKind::BufferView,
        handle_of(unsafe { *buffer_view }),
        object,
        ResourceEntry::BufferView { buffer },
    );
    result
}

pub unsafe extern "system" fn destroy_buffer_view(
    device: vk::Device,
    buffer_view: vk::BufferView,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_buffer_view)(device, buffer_view, allocator) };
    state::destroy_object_shared(ObjectKind::BufferView, handle_of(buffer_view));
}

pub unsafe extern "system" fn create_sampler(
    device: vk::Device,
    create_info: *const vk::SamplerCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    sampler: *mut vk::Sampler,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_sampler)(device, create_info, allocator, sampler) };
    if result != vk::Result::SUCCESS || sampler.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let object = Object::Sampler(translate::sampler(unsafe { &*create_info }));
    state::register_object_shared(
        device,
        ObjectKind::Sampler,
        handle_of(unsafe { *sampler }),
        object,
        ResourceEntry::Other,
    );
    result
}

pub unsafe extern "system" fn create_shaders(
    device: vk::Device,
    create_info_count: u32,
    create_infos: *const vk::ShaderCreateInfoEXT<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    shaders: *mut vk::ShaderEXT,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(create) = state::next_function(next.create_shaders, "vkCreateShadersEXT") else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { create(device, create_info_count, create_infos, allocator, shaders) };
    if result != vk::Result::SUCCESS
        || shaders.is_null()
        || create_infos.is_null()
        || create_info_count == 0
    {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let infos = unsafe { std::slice::from_raw_parts(create_infos, create_info_count as usize) };
    let created = unsafe { std::slice::from_raw_parts(shaders, create_info_count as usize) };
    for (info, shader) in infos.iter().zip(created.iter()) {
        let object = Object::ShaderObject(translate::shader_object(info));
        state::register_object_shared(
            device,
            ObjectKind::ShaderObject,
            handle_of(*shader),
            object,
            ResourceEntry::Other,
        );
    }
    result
}

pub unsafe extern "system" fn destroy_shader(
    device: vk::Device,
    shader: vk::ShaderEXT,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    let Some(destroy) = state::next_function(next.destroy_shader, "vkDestroyShaderEXT") else {
        return;
    };
    unsafe { destroy(device, shader, allocator) };
    state::destroy_object_shared(ObjectKind::ShaderObject, handle_of(shader));
}

pub unsafe extern "system" fn create_sampler_ycbcr_conversion(
    device: vk::Device,
    create_info: *const vk::SamplerYcbcrConversionCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    conversion: *mut vk::SamplerYcbcrConversion,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(create) = state::next_function(
        next.create_sampler_ycbcr_conversion,
        "vkCreateSamplerYcbcrConversion",
    ) else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { create(device, create_info, allocator, conversion) };
    if result != vk::Result::SUCCESS || conversion.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let object = Object::SamplerYcbcrConversion(translate::sampler_ycbcr_conversion(unsafe {
        &*create_info
    }));
    state::register_object_shared(
        device,
        ObjectKind::SamplerYcbcrConversion,
        handle_of(unsafe { *conversion }),
        object,
        ResourceEntry::Other,
    );
    result
}

pub unsafe extern "system" fn destroy_sampler_ycbcr_conversion(
    device: vk::Device,
    conversion: vk::SamplerYcbcrConversion,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    let Some(destroy) = state::next_function(
        next.destroy_sampler_ycbcr_conversion,
        "vkDestroySamplerYcbcrConversion",
    ) else {
        return;
    };
    unsafe { destroy(device, conversion, allocator) };
    state::destroy_object_shared(ObjectKind::SamplerYcbcrConversion, handle_of(conversion));
}

pub unsafe extern "system" fn destroy_sampler(
    device: vk::Device,
    sampler: vk::Sampler,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_sampler)(device, sampler, allocator) };
    state::destroy_object_shared(ObjectKind::Sampler, handle_of(sampler));
}

pub unsafe extern "system" fn create_shader_module(
    device: vk::Device,
    create_info: *const vk::ShaderModuleCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    shader_module: *mut vk::ShaderModule,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result =
        unsafe { (next.create_shader_module)(device, create_info, allocator, shader_module) };
    if result != vk::Result::SUCCESS || shader_module.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let object = Object::Shader(translate::shader(unsafe { &*create_info }));
    state::register_object_shared(
        device,
        ObjectKind::Shader,
        handle_of(unsafe { *shader_module }),
        object,
        ResourceEntry::Other,
    );
    result
}

pub unsafe extern "system" fn destroy_shader_module(
    device: vk::Device,
    shader_module: vk::ShaderModule,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_shader_module)(device, shader_module, allocator) };
    state::destroy_object_shared(ObjectKind::Shader, handle_of(shader_module));
}

pub unsafe extern "system" fn create_render_pass(
    device: vk::Device,
    create_info: *const vk::RenderPassCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    render_pass: *mut vk::RenderPass,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_render_pass)(device, create_info, allocator, render_pass) };
    if result != vk::Result::SUCCESS || render_pass.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let object = Object::RenderPass(translate::render_pass(unsafe { &*create_info }));
    register_render_pass(device, unsafe { *render_pass }, object);
    result
}

pub unsafe extern "system" fn create_render_pass2(
    device: vk::Device,
    create_info: *const vk::RenderPassCreateInfo2<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    render_pass: *mut vk::RenderPass,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_create) = next.create_render_pass2 else {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    };
    let result = unsafe { next_create(device, create_info, allocator, render_pass) };
    if result != vk::Result::SUCCESS || render_pass.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let object = Object::RenderPass(translate::render_pass2(unsafe { &*create_info }));
    register_render_pass(device, unsafe { *render_pass }, object);
    result
}

fn register_render_pass(device: vk::Device, render_pass: vk::RenderPass, object: Object) {
    let final_layouts = match &object {
        Object::RenderPass(pass) => pass
            .attachments
            .iter()
            .map(|attachment| AttachmentLayouts {
                color: attachment.final_layout,
                stencil: attachment.stencil_final_layout,
            })
            .collect(),
        _ => Vec::new(),
    };
    let id = state::register_object_shared(
        device,
        ObjectKind::RenderPass,
        handle_of(render_pass),
        object,
        ResourceEntry::Other,
    );
    state::tables()
        .render_pass_final_layouts
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(id, final_layouts);
}

pub unsafe extern "system" fn destroy_render_pass(
    device: vk::Device,
    render_pass: vk::RenderPass,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_render_pass)(device, render_pass, allocator) };
    let handle = handle_of(render_pass);
    if let Some(id) = state::tables().handles().id(ObjectKind::RenderPass, handle) {
        state::tables()
            .render_pass_final_layouts
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&id);
    }
    state::destroy_object_shared(ObjectKind::RenderPass, handle);
}

pub unsafe extern "system" fn create_framebuffer(
    device: vk::Device,
    create_info: *const vk::FramebufferCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    framebuffer: *mut vk::Framebuffer,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if create_info.is_null() || framebuffer.is_null() {
        return unsafe { (next.create_framebuffer)(device, create_info, allocator, framebuffer) };
    }
    let original = unsafe { &*create_info };
    if !state::tables().capturing() {
        return unsafe { (next.create_framebuffer)(device, create_info, allocator, framebuffer) };
    }
    let attachments = state::render_pass_attachments(original.render_pass);
    let contract = unsafe {
        crate::ffi::chain_find::<vk::FramebufferAttachmentsCreateInfo<'_>>(
            original.p_next,
            vk::StructureType::FRAMEBUFFER_ATTACHMENTS_CREATE_INFO.as_raw(),
        )
    }
    .map(|contract| unsafe { &*contract });
    let images: &[vk::FramebufferAttachmentImageInfo<'_>] = match contract {
        Some(contract) if !contract.p_attachment_image_infos.is_null() => unsafe {
            std::slice::from_raw_parts(
                contract.p_attachment_image_infos,
                contract.attachment_image_info_count as usize,
            )
        },
        _ => &[],
    };
    let usages: Vec<(u32, u32)> = images
        .iter()
        .enumerate()
        .map(|(index, image)| {
            let usage = image.usage;
            let patched = attachments
                .get(index)
                .filter(|_| !transient_attachment(usage))
                .map(|(format, samples)| {
                    let wanted = usage | IMAGE_TRANSFER_USAGE;
                    if state::image_format_supports_shared(
                        device,
                        &attachment_image_info(image, *format, *samples, wanted),
                        wanted,
                    ) {
                        wanted
                    } else {
                        usage
                    }
                })
                .unwrap_or(usage);
            (usage.as_raw(), patched.as_raw())
        })
        .collect();
    let changed = usages.iter().any(|(before, after)| before != after);
    let patched_infos: Vec<vk::FramebufferAttachmentImageInfo<'_>> = images
        .iter()
        .enumerate()
        .map(|(index, image)| {
            let patched = vk::ImageUsageFlags::from_raw(usages[index].1);
            let view_formats = if image.p_view_formats.is_null() {
                &[][..]
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        image.p_view_formats,
                        image.view_format_count as usize,
                    )
                }
            };
            vk::FramebufferAttachmentImageInfo::default()
                .flags(image.flags)
                .usage(patched)
                .width(image.width)
                .height(image.height)
                .layer_count(image.layer_count)
                .view_formats(view_formats)
        })
        .collect();
    let mut patched_create = vk::FramebufferAttachmentsCreateInfo::default();
    if changed {
        patched_create =
            vk::FramebufferAttachmentsCreateInfo::default().attachment_image_infos(&patched_infos);
        patched_create.p_next = contract
            .map(|contract| contract.p_next)
            .unwrap_or(std::ptr::null());
    }
    let result = if changed {
        let mut info = *original;
        info.p_next = (&patched_create as *const vk::FramebufferAttachmentsCreateInfo<'_>)
            .cast::<std::ffi::c_void>();
        unsafe { (next.create_framebuffer)(device, &info, allocator, framebuffer) }
    } else {
        unsafe { (next.create_framebuffer)(device, create_info, allocator, framebuffer) }
    };
    if result != vk::Result::SUCCESS || framebuffer.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let usages: Vec<u32> = patched_infos
        .iter()
        .map(|image| image.usage.as_raw())
        .collect();
    let object = Object::Framebuffer(translate::framebuffer(
        original,
        if changed { Some(&usages) } else { None },
    ));
    let images = match &object {
        Object::Framebuffer(framebuffer) => framebuffer
            .attachments
            .iter()
            .map(|view| crate::frame::image_of_view_shared(*view).unwrap_or(*view))
            .collect(),
        _ => Vec::new(),
    };
    let id = state::register_object_shared(
        device,
        ObjectKind::Framebuffer,
        handle_of(unsafe { *framebuffer }),
        object,
        ResourceEntry::Other,
    );
    state::tables()
        .framebuffer_images
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(id, images);
    result
}

pub unsafe extern "system" fn destroy_framebuffer(
    device: vk::Device,
    framebuffer: vk::Framebuffer,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_framebuffer)(device, framebuffer, allocator) };
    let handle = handle_of(framebuffer);
    if let Some(id) = state::tables()
        .handles()
        .id(ObjectKind::Framebuffer, handle)
    {
        state::tables()
            .framebuffer_images
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&id);
    }
    state::destroy_object_shared(ObjectKind::Framebuffer, handle);
}

pub unsafe extern "system" fn create_descriptor_set_layout(
    device: vk::Device,
    create_info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    layout: *mut vk::DescriptorSetLayout,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result =
        unsafe { (next.create_descriptor_set_layout)(device, create_info, allocator, layout) };
    if result != vk::Result::SUCCESS || layout.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let mut object =
        Object::DescriptorSetLayout(translate::descriptor_set_layout(unsafe { &*create_info }));
    if let Object::DescriptorSetLayout(layout_object) = &mut object
        && unsafe { (*create_info).flags }
            .contains(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
    {
        layout_object.descriptor_buffer =
            descriptor_buffer_layout(&next, device, unsafe { *layout }, layout_object);
    }
    state::register_object_shared(
        device,
        ObjectKind::DescriptorSetLayout,
        handle_of(unsafe { *layout }),
        object,
        ResourceEntry::Other,
    );
    result
}

fn descriptor_buffer_layout(
    next: &crate::ffi::DeviceNext,
    device: vk::Device,
    layout: vk::DescriptorSetLayout,
    object: &DescriptorSetLayout,
) -> Option<DescriptorBufferLayout> {
    let size_query = next.get_descriptor_set_layout_size?;
    let offset_query = next.get_descriptor_set_layout_binding_offset?;
    let mut size = 0u64;
    unsafe { size_query(device, layout, &mut size) };
    let mut binding_offsets = Vec::with_capacity(object.bindings.len());
    for binding in &object.bindings {
        let mut offset = 0u64;
        unsafe { offset_query(device, layout, binding.binding, &mut offset) };
        binding_offsets.push(offset);
    }
    Some(DescriptorBufferLayout {
        size,
        binding_offsets,
    })
}

pub unsafe extern "system" fn get_descriptor_set_layout_size(
    device: vk::Device,
    layout: vk::DescriptorSetLayout,
    size: *mut vk::DeviceSize,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    let Some(query) = state::next_function(
        next.get_descriptor_set_layout_size,
        "vkGetDescriptorSetLayoutSizeEXT",
    ) else {
        return;
    };
    unsafe { query(device, layout, size) };
}

pub unsafe extern "system" fn get_descriptor_set_layout_binding_offset(
    device: vk::Device,
    layout: vk::DescriptorSetLayout,
    binding: u32,
    offset: *mut vk::DeviceSize,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    let Some(query) = state::next_function(
        next.get_descriptor_set_layout_binding_offset,
        "vkGetDescriptorSetLayoutBindingOffsetEXT",
    ) else {
        return;
    };
    unsafe { query(device, layout, binding, offset) };
}

pub unsafe extern "system" fn get_descriptor(
    device: vk::Device,
    info: *const vk::DescriptorGetInfoEXT<'_>,
    data_size: usize,
    descriptor: *mut std::ffi::c_void,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    let Some(query) = state::next_function(next.get_descriptor, "vkGetDescriptorEXT") else {
        return;
    };
    unsafe { query(device, info, data_size, descriptor) };
    if info.is_null() || descriptor.is_null() {
        return;
    }
    let info = unsafe { &*info };
    let Some((kind, content)) = descriptor_get_info(info) else {
        return;
    };
    state::record_descriptor_write_shared(descriptor as usize, data_size as u64, kind, content);
}

fn descriptor_buffer_content(
    address: u64,
    range: u64,
    format: u32,
    texel: bool,
) -> DescriptorContent {
    let Some((buffer, offset)) = state::buffer_at_address(address) else {
        if address != 0 {
            state::warning_now(format!(
                "a descriptor buffer write names device address {address:#x}, which belongs to no captured buffer"
            ));
        }
        return DescriptorContent::Unused;
    };
    if texel {
        DescriptorContent::TexelBufferRange {
            buffer,
            offset,
            size: range,
            format,
        }
    } else {
        DescriptorContent::Buffer {
            buffer,
            offset,
            size: range,
        }
    }
}

fn descriptor_get_info(
    info: &vk::DescriptorGetInfoEXT<'_>,
) -> Option<(DescriptorKind, DescriptorContent)> {
    let content = unsafe {
        match info.ty {
            vk::DescriptorType::SAMPLER => {
                let pointer = info.data.p_sampler;
                if pointer.is_null() {
                    return None;
                }
                let sampler = *pointer;
                if sampler.is_null() {
                    return None;
                }
                let sampler = state::object_id_of(ObjectKind::Sampler, handle_of(sampler));
                DescriptorContent::Image {
                    view: lampas_core::ObjectId::NONE,
                    sampler: Some(sampler),
                    layout: 0,
                }
            }
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            | vk::DescriptorType::SAMPLED_IMAGE
            | vk::DescriptorType::STORAGE_IMAGE
            | vk::DescriptorType::INPUT_ATTACHMENT => {
                let pointer = match info.ty {
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
                        info.data.p_combined_image_sampler
                    }
                    vk::DescriptorType::SAMPLED_IMAGE => info.data.p_sampled_image,
                    vk::DescriptorType::STORAGE_IMAGE => info.data.p_storage_image,
                    _ => info.data.p_input_attachment_image,
                };
                if pointer.is_null() {
                    return None;
                }
                let image = &*pointer;
                let view = state::object_id_of(ObjectKind::ImageView, handle_of(image.image_view));
                let sampler = if image.sampler.is_null() {
                    None
                } else {
                    Some(state::object_id_of(
                        ObjectKind::Sampler,
                        handle_of(image.sampler),
                    ))
                };
                DescriptorContent::Image {
                    view,
                    sampler,
                    layout: image.image_layout.as_raw() as u32,
                }
            }
            vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER => {
                let pointer = if info.ty == vk::DescriptorType::UNIFORM_BUFFER {
                    info.data.p_uniform_buffer
                } else {
                    info.data.p_storage_buffer
                };
                if pointer.is_null() {
                    return None;
                }
                let address = *pointer;
                descriptor_buffer_content(address.address, address.range, 0, false)
            }
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                let pointer = if info.ty == vk::DescriptorType::UNIFORM_TEXEL_BUFFER {
                    info.data.p_uniform_texel_buffer
                } else {
                    info.data.p_storage_texel_buffer
                };
                if pointer.is_null() {
                    return None;
                }
                let address = *pointer;
                descriptor_buffer_content(
                    address.address,
                    address.range,
                    address.format.as_raw() as u32,
                    true,
                )
            }
            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR => {
                let address = info.data.acceleration_structure;
                let structure = if address == 0 {
                    lampas_core::ObjectId::NONE
                } else {
                    match state::acceleration_structure_at_address(address) {
                        Some(structure) => structure,
                        None => {
                            state::warning_now(format!(
                                "a descriptor buffer write names acceleration structure address {address:#x}, which belongs to no captured structure"
                            ));
                            return None;
                        }
                    }
                };
                DescriptorContent::AccelerationStructure {
                    acceleration_structure: structure,
                }
            }
            other => {
                state::warning_now(format!(
                    "descriptor buffer write of type {} is not captured",
                    other.as_raw()
                ));
                return None;
            }
        }
    };
    let kind = DescriptorKind::from_vulkan(info.ty.as_raw() as u32)?;
    Some((kind, content))
}

pub unsafe extern "system" fn destroy_descriptor_set_layout(
    device: vk::Device,
    layout: vk::DescriptorSetLayout,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_descriptor_set_layout)(device, layout, allocator) };
    state::destroy_object_shared(ObjectKind::DescriptorSetLayout, handle_of(layout));
}

pub unsafe extern "system" fn create_pipeline_layout(
    device: vk::Device,
    create_info: *const vk::PipelineLayoutCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    layout: *mut vk::PipelineLayout,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_pipeline_layout)(device, create_info, allocator, layout) };
    if result != vk::Result::SUCCESS || layout.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let object = Object::PipelineLayout(translate::pipeline_layout(unsafe { &*create_info }));
    state::register_object_shared(
        device,
        ObjectKind::PipelineLayout,
        handle_of(unsafe { *layout }),
        object,
        ResourceEntry::Other,
    );
    result
}

pub unsafe extern "system" fn destroy_pipeline_layout(
    device: vk::Device,
    layout: vk::PipelineLayout,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_pipeline_layout)(device, layout, allocator) };
    state::destroy_object_shared(ObjectKind::PipelineLayout, handle_of(layout));
}

pub unsafe extern "system" fn create_graphics_pipelines(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    count: u32,
    create_infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    pipelines: *mut vk::Pipeline,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe {
        (next.create_graphics_pipelines)(
            device,
            pipeline_cache,
            count,
            create_infos,
            allocator,
            pipelines,
        )
    };
    if pipelines.is_null() || create_infos.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let infos = unsafe { std::slice::from_raw_parts(create_infos, count as usize) };
    let created = unsafe { std::slice::from_raw_parts(pipelines, count as usize) };
    for (info, pipeline) in infos.iter().zip(created.iter()) {
        if pipeline.is_null() {
            continue;
        }
        let object = Object::GraphicsPipeline(Box::new(translate::graphics_pipeline(info)));
        state::register_object_shared(
            device,
            ObjectKind::GraphicsPipeline,
            handle_of(*pipeline),
            object,
            ResourceEntry::Other,
        );
    }
    result
}

pub unsafe extern "system" fn create_compute_pipelines(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    count: u32,
    create_infos: *const vk::ComputePipelineCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    pipelines: *mut vk::Pipeline,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe {
        (next.create_compute_pipelines)(
            device,
            pipeline_cache,
            count,
            create_infos,
            allocator,
            pipelines,
        )
    };
    if pipelines.is_null() || create_infos.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let infos = unsafe { std::slice::from_raw_parts(create_infos, count as usize) };
    let created = unsafe { std::slice::from_raw_parts(pipelines, count as usize) };
    for (info, pipeline) in infos.iter().zip(created.iter()) {
        if pipeline.is_null() {
            continue;
        }
        let object = Object::ComputePipeline(translate::compute_pipeline(info));
        state::register_object_shared(
            device,
            ObjectKind::ComputePipeline,
            handle_of(*pipeline),
            object,
            ResourceEntry::Other,
        );
    }
    result
}

pub unsafe extern "system" fn destroy_pipeline(
    device: vk::Device,
    pipeline: vk::Pipeline,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_pipeline)(device, pipeline, allocator) };
    let handle = handle_of(pipeline);
    let kind = state::pipeline_kind_shared(handle).unwrap_or(ObjectKind::GraphicsPipeline);
    state::destroy_object_shared(kind, handle);
}

pub unsafe extern "system" fn allocate_descriptor_sets(
    device: vk::Device,
    allocate_info: *const vk::DescriptorSetAllocateInfo<'_>,
    descriptor_sets: *mut vk::DescriptorSet,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.allocate_descriptor_sets)(device, allocate_info, descriptor_sets) };
    if result != vk::Result::SUCCESS || descriptor_sets.is_null() || allocate_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let info = unsafe { &*allocate_info };
    if info.p_set_layouts.is_null() {
        return result;
    }
    let layouts = unsafe {
        std::slice::from_raw_parts(info.p_set_layouts, info.descriptor_set_count as usize)
    };
    let created =
        unsafe { std::slice::from_raw_parts(descriptor_sets, info.descriptor_set_count as usize) };
    let pool = handle_of(info.descriptor_pool);
    let counts = crate::translate::variable_descriptor_counts(info);
    for (index, (layout, set)) in layouts.iter().zip(created.iter()).enumerate() {
        let layout_id = state::object_id_of(ObjectKind::DescriptorSetLayout, handle_of(*layout));
        let Some(binding_counts) =
            state::layout_binding_counts(layout_id, counts.get(index).copied())
        else {
            state::blocker_now(format!(
                "descriptor set from layout #{layout_id} is allocated from a layout the capture no longer holds, so its descriptor counts are unknown"
            ));
            continue;
        };
        let id = state::register_object_shared(
            device,
            ObjectKind::DescriptorSet,
            handle_of(*set),
            Object::DescriptorSet(DescriptorSet {
                layout: layout_id,
                counts: binding_counts,
            }),
            ResourceEntry::Other,
        );
        state::register_descriptor_set_shared(id, pool);
    }
    result
}

pub unsafe extern "system" fn free_descriptor_sets(
    device: vk::Device,
    pool: vk::DescriptorPool,
    count: u32,
    descriptor_sets: *const vk::DescriptorSet,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.free_descriptor_sets)(device, pool, count, descriptor_sets) };
    if result != vk::Result::SUCCESS || descriptor_sets.is_null() || count == 0 {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let sets = unsafe { std::slice::from_raw_parts(descriptor_sets, count as usize) };
    let ids: Vec<lampas_core::ObjectId> = sets
        .iter()
        .map(|set| state::object_id_of(ObjectKind::DescriptorSet, handle_of(*set)))
        .collect();
    state::forget_descriptor_sets_shared(&ids);
    result
}

pub unsafe extern "system" fn reset_descriptor_pool(
    device: vk::Device,
    pool: vk::DescriptorPool,
    flags: vk::DescriptorPoolResetFlags,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.reset_descriptor_pool)(device, pool, flags) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    if state::tables().capturing() {
        state::forget_descriptor_pool_shared(handle_of(pool));
    }
    result
}

pub unsafe extern "system" fn destroy_descriptor_pool(
    device: vk::Device,
    pool: vk::DescriptorPool,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_descriptor_pool)(device, pool, allocator) };
    if state::tables().capturing() {
        state::forget_descriptor_pool_shared(handle_of(pool));
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawImageInfo {
    sampler: u64,
    image_view: u64,
    image_layout: u32,
    _padding: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawBufferInfo {
    buffer: u64,
    offset: u64,
    range: u64,
}

pub(crate) fn template_bindings(
    template: &state::UpdateTemplateData,
    data: *const std::ffi::c_void,
) -> Vec<DescriptorBindingContent> {
    if data.is_null() {
        state::warning_now("a descriptor update template was applied with null data".to_owned());
        return Vec::new();
    }
    let base = data.cast::<u8>();
    let mut bindings = Vec::new();
    for entry in &template.entries {
        let element_size = match entry.descriptor_type {
            4 | 5 => 8,
            _ => 24,
        };
        let stride = if entry.stride == 0 {
            element_size
        } else {
            entry.stride
        };
        for index in 0..entry.count {
            let pointer = unsafe { base.add((entry.offset + stride * u64::from(index)) as usize) };
            let array_index = entry.array_element + index;
            let Some(kind) = DescriptorKind::from_raw(entry.descriptor_type) else {
                state::warning_now(format!(
                    "descriptor update template descriptor type {} is not captured",
                    entry.descriptor_type
                ));
                continue;
            };
            match entry.descriptor_type {
                0..=3 | 10 => {
                    let info = unsafe { std::ptr::read_unaligned(pointer.cast::<RawImageInfo>()) };
                    let view = if info.image_view == 0 {
                        lampas_core::ObjectId::NONE
                    } else {
                        state::object_id_of(ObjectKind::ImageView, info.image_view as usize)
                    };
                    let sampler = if info.sampler == 0 {
                        None
                    } else {
                        Some(state::object_id_of(
                            ObjectKind::Sampler,
                            info.sampler as usize,
                        ))
                    };
                    bindings.push(DescriptorBindingContent {
                        binding: entry.binding,
                        array_index,
                        descriptor_type: kind,
                        content: DescriptorContent::Image {
                            view,
                            sampler,
                            layout: info.image_layout,
                        },
                    });
                }
                6..=9 => {
                    let info = unsafe { std::ptr::read_unaligned(pointer.cast::<RawBufferInfo>()) };
                    let buffer = state::object_id_of(ObjectKind::Buffer, info.buffer as usize);
                    bindings.push(DescriptorBindingContent {
                        binding: entry.binding,
                        array_index,
                        descriptor_type: kind,
                        content: DescriptorContent::Buffer {
                            buffer,
                            offset: info.offset,
                            size: info.range,
                        },
                    });
                }
                4 | 5 => {
                    let view = unsafe { std::ptr::read_unaligned(pointer.cast::<u64>()) };
                    bindings.push(DescriptorBindingContent {
                        binding: entry.binding,
                        array_index,
                        descriptor_type: kind,
                        content: DescriptorContent::TexelBuffer {
                            view: state::object_id_of(ObjectKind::BufferView, view as usize),
                        },
                    });
                }
                descriptor_type => state::warning_now(format!(
                    "descriptor update template descriptor type {descriptor_type} is not captured"
                )),
            }
        }
    }
    bindings
}

pub unsafe extern "system" fn create_descriptor_update_template(
    device: vk::Device,
    create_info: *const vk::DescriptorUpdateTemplateCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    template: *mut vk::DescriptorUpdateTemplate,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(create) = next.create_descriptor_update_template else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { create(device, create_info, allocator, template) };
    if result != vk::Result::SUCCESS || create_info.is_null() || template.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let info = unsafe { &*create_info };
    let entries = if info.p_descriptor_update_entries.is_null() {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_descriptor_update_entries,
                info.descriptor_update_entry_count as usize,
            )
        }
        .iter()
        .map(|entry| state::UpdateTemplateEntry {
            binding: entry.dst_binding,
            array_element: entry.dst_array_element,
            descriptor_type: entry.descriptor_type.as_raw() as u32,
            offset: entry.offset as u64,
            stride: entry.stride as u64,
            count: entry.descriptor_count,
        })
        .collect()
    };
    state::tables().update_templates_write().insert(
        handle_of(unsafe { *template }),
        state::UpdateTemplateData {
            bind_point: info.pipeline_bind_point.as_raw() as u32,
            entries,
        },
    );
    result
}

pub unsafe extern "system" fn destroy_descriptor_update_template(
    device: vk::Device,
    template: vk::DescriptorUpdateTemplate,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    let Some(destroy) = state::next_function(
        next.destroy_descriptor_update_template,
        "vkDestroyDescriptorUpdateTemplate",
    ) else {
        return;
    };
    unsafe { destroy(device, template, allocator) };
    if state::tables().capturing() {
        state::tables()
            .update_templates_write()
            .remove(&handle_of(template));
    }
}

pub unsafe extern "system" fn update_descriptor_set_with_template(
    device: vk::Device,
    set: vk::DescriptorSet,
    template: vk::DescriptorUpdateTemplate,
    data: *const std::ffi::c_void,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    let Some(update) = state::next_function(
        next.update_descriptor_set_with_template,
        "vkUpdateDescriptorSetWithTemplate",
    ) else {
        return;
    };
    unsafe { update(device, set, template, data) };
    if !state::tables().capturing() || set.is_null() {
        return;
    }
    let Some(template_data) = state::update_template_of(handle_of(template)) else {
        state::warning_now(format!(
            "descriptor update template 0x{:x} was never captured",
            template.as_raw()
        ));
        return;
    };
    let set = state::object_id_of(ObjectKind::DescriptorSet, handle_of(set));
    let bindings = template_bindings(&template_data, data);
    if !bindings.is_empty() {
        state::apply_descriptor_write_shared(set, &bindings);
    }
}

pub unsafe extern "system" fn update_descriptor_sets(
    device: vk::Device,
    write_count: u32,
    writes: *const vk::WriteDescriptorSet<'_>,
    copy_count: u32,
    copies: *const vk::CopyDescriptorSet<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.update_descriptor_sets)(device, write_count, writes, copy_count, copies) };
    if !state::tables().capturing() {
        return;
    }
    let mut updates: std::collections::BTreeMap<
        lampas_core::ObjectId,
        Vec<DescriptorBindingContent>,
    > = std::collections::BTreeMap::new();
    if !writes.is_null() {
        let writes = unsafe { std::slice::from_raw_parts(writes, write_count as usize) };
        for write in writes {
            if write.dst_set.is_null() {
                continue;
            }
            let set = state::object_id_of(ObjectKind::DescriptorSet, handle_of(write.dst_set));
            let bindings = descriptor_writes(write);
            updates.entry(set).or_default().extend(bindings);
        }
    }
    if !copies.is_null() {
        let copies = unsafe { std::slice::from_raw_parts(copies, copy_count as usize) };
        for copy in copies {
            if copy.src_set.is_null() || copy.dst_set.is_null() {
                continue;
            }
            let source = state::object_id_of(ObjectKind::DescriptorSet, handle_of(copy.src_set));
            let destination =
                state::object_id_of(ObjectKind::DescriptorSet, handle_of(copy.dst_set));
            let Some(bindings) = state::descriptor_bindings_shared(source) else {
                continue;
            };
            let copied: Vec<DescriptorBindingContent> = bindings
                .iter()
                .filter(|binding| {
                    binding.binding == copy.src_binding
                        && binding.array_index >= copy.src_array_element
                        && binding.array_index
                            < copy.src_array_element.saturating_add(copy.descriptor_count)
                })
                .map(|binding| DescriptorBindingContent {
                    binding: copy.dst_binding,
                    array_index: copy.dst_array_element
                        + (binding.array_index - copy.src_array_element),
                    descriptor_type: binding.descriptor_type,
                    content: binding.content.clone(),
                })
                .collect();
            updates.entry(destination).or_default().extend(copied);
        }
    }
    for (set, bindings) in updates {
        if bindings.is_empty() {
            continue;
        }
        state::apply_descriptor_write_shared(set, &bindings);
    }
}

pub(crate) fn descriptor_writes(
    write: &vk::WriteDescriptorSet<'_>,
) -> Vec<DescriptorBindingContent> {
    let contents = descriptor_contents(write);
    if contents.is_empty() {
        return Vec::new();
    }
    let set = state::object_id_of(ObjectKind::DescriptorSet, handle_of(write.dst_set));
    let Some(targets) = state::descriptor_write_targets(
        set,
        write.dst_binding,
        write.dst_array_element,
        contents.len(),
    ) else {
        state::warning_now(format!(
            "descriptor write targets set #{set}, which the capture does not hold"
        ));
        return Vec::new();
    };
    if targets.len() != contents.len() {
        state::warning_now(format!(
            "descriptor write to set #{set} binding {} updates {} descriptors, but the set holds only {} array elements from that element on",
            write.dst_binding,
            contents.len(),
            targets.len()
        ));
        return Vec::new();
    }
    assemble(targets, contents)
}

pub(crate) fn push_descriptor_writes(
    layout: ObjectId,
    set: u32,
    write: &vk::WriteDescriptorSet<'_>,
) -> Vec<DescriptorBindingContent> {
    let contents = descriptor_contents(write);
    if contents.is_empty() {
        return Vec::new();
    }
    let Some(targets) = state::push_descriptor_targets(
        layout,
        set,
        write.dst_binding,
        write.dst_array_element,
        contents.len(),
    ) else {
        state::warning_now(format!(
            "push descriptor write targets set {set} of layout #{layout}, which the capture does not hold"
        ));
        return Vec::new();
    };
    if targets.len() != contents.len() {
        state::warning_now(format!(
            "push descriptor write to set {set} binding {} updates {} descriptors, but the set layout holds only {} array elements from that element on",
            write.dst_binding,
            contents.len(),
            targets.len()
        ));
        return Vec::new();
    }
    assemble(targets, contents)
}

fn assemble(
    targets: Vec<(u32, u32)>,
    contents: Vec<(DescriptorKind, DescriptorContent)>,
) -> Vec<DescriptorBindingContent> {
    targets
        .into_iter()
        .zip(contents)
        .map(
            |((binding, array_index), (descriptor_type, content))| DescriptorBindingContent {
                binding,
                array_index,
                descriptor_type,
                content,
            },
        )
        .collect()
}

fn descriptor_contents(
    write: &vk::WriteDescriptorSet<'_>,
) -> Vec<(DescriptorKind, DescriptorContent)> {
    let descriptor_type = write.descriptor_type.as_raw() as u32;
    let Some(kind) = DescriptorKind::from_vulkan(descriptor_type) else {
        state::warning_now(format!("descriptor type {descriptor_type} is not captured"));
        return Vec::new();
    };
    match write.descriptor_type {
        vk::DescriptorType::SAMPLER
        | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
        | vk::DescriptorType::SAMPLED_IMAGE
        | vk::DescriptorType::STORAGE_IMAGE
        | vk::DescriptorType::INPUT_ATTACHMENT => {
            if write.p_image_info.is_null() {
                return Vec::new();
            }
            let images = unsafe {
                std::slice::from_raw_parts(write.p_image_info, write.descriptor_count as usize)
            };
            images
                .iter()
                .map(|image| {
                    let view =
                        state::object_id_of(ObjectKind::ImageView, handle_of(image.image_view));
                    let sampler = if image.sampler.is_null() {
                        None
                    } else {
                        Some(state::object_id_of(
                            ObjectKind::Sampler,
                            handle_of(image.sampler),
                        ))
                    };
                    (
                        kind,
                        DescriptorContent::Image {
                            view,
                            sampler,
                            layout: image.image_layout.as_raw() as u32,
                        },
                    )
                })
                .collect()
        }
        vk::DescriptorType::UNIFORM_BUFFER
        | vk::DescriptorType::STORAGE_BUFFER
        | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
        | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => {
            if write.p_buffer_info.is_null() {
                return Vec::new();
            }
            let buffers = unsafe {
                std::slice::from_raw_parts(write.p_buffer_info, write.descriptor_count as usize)
            };
            buffers
                .iter()
                .map(|buffer| {
                    let buffer_id =
                        state::object_id_of(ObjectKind::Buffer, handle_of(buffer.buffer));
                    (
                        kind,
                        DescriptorContent::Buffer {
                            buffer: buffer_id,
                            offset: buffer.offset,
                            size: buffer.range,
                        },
                    )
                })
                .collect()
        }
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
            if write.p_texel_buffer_view.is_null() {
                return Vec::new();
            }
            let views = unsafe {
                std::slice::from_raw_parts(
                    write.p_texel_buffer_view,
                    write.descriptor_count as usize,
                )
            };
            views
                .iter()
                .map(|view| {
                    (
                        kind,
                        DescriptorContent::TexelBuffer {
                            view: state::object_id_of(ObjectKind::BufferView, handle_of(*view)),
                        },
                    )
                })
                .collect()
        }
        vk::DescriptorType::ACCELERATION_STRUCTURE_KHR => {
            let Some(pointer) = (unsafe {
                crate::ffi::chain_find::<vk::WriteDescriptorSetAccelerationStructureKHR<'_>>(
                    write.p_next,
                    vk::StructureType::WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR.as_raw(),
                )
            }) else {
                return Vec::new();
            };
            let info = unsafe { &*pointer };
            if info.p_acceleration_structures.is_null() {
                return Vec::new();
            }
            let structures = unsafe {
                std::slice::from_raw_parts(
                    info.p_acceleration_structures,
                    info.acceleration_structure_count as usize,
                )
            };
            structures
                .iter()
                .map(|structure| {
                    (
                        kind,
                        DescriptorContent::AccelerationStructure {
                            acceleration_structure: state::object_id_of(
                                ObjectKind::AccelerationStructure,
                                handle_of(*structure),
                            ),
                        },
                    )
                })
                .collect()
        }
        vk::DescriptorType::INLINE_UNIFORM_BLOCK => {
            let Some(pointer) = (unsafe {
                crate::ffi::chain_find::<vk::WriteDescriptorSetInlineUniformBlock<'_>>(
                    write.p_next,
                    vk::StructureType::WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK.as_raw(),
                )
            }) else {
                return Vec::new();
            };
            let info = unsafe { &*pointer };
            let bytes = if info.p_data.is_null() || info.data_size == 0 {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(info.p_data.cast::<u8>(), info.data_size as usize)
                }
                .to_vec()
            };
            vec![(kind, DescriptorContent::InlineUniform { bytes })]
        }
        _ => {
            state::warning_now(format!("descriptor type {descriptor_type} is not captured"));
            Vec::new()
        }
    }
}

pub unsafe extern "system" fn create_swapchain(
    device: vk::Device,
    create_info: *const vk::SwapchainCreateInfoKHR<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    swapchain: *mut vk::SwapchainKHR,
) -> vk::Result {
    let (next_create, capturing, physical) = {
        let Some(next) = state::device_next(device) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let Some(next_create) = next.create_swapchain else {
            return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
        };
        (
            next_create,
            state::tables().capturing(),
            state::physical_device_of_shared(device),
        )
    };
    let mut usage = if capturing && !create_info.is_null() {
        physical
            .map(|physical| safe_swapchain_usage(physical, unsafe { &*create_info }))
            .unwrap_or_else(|| unsafe { *create_info }.image_usage)
    } else {
        vk::ImageUsageFlags::empty()
    };
    let mut patched = match create_info.is_null() {
        true => None,
        false => Some(unsafe { *create_info }),
    };
    if let Some(info) = patched.as_mut() {
        info.image_usage = usage;
    }
    let patched_differs = capturing
        && patched
            .is_some_and(|patched| patched.image_usage != unsafe { *create_info }.image_usage);
    let info = match (&patched, patched_differs) {
        (Some(patched), true) => patched as *const vk::SwapchainCreateInfoKHR<'_>,
        _ => create_info,
    };
    let mut result = unsafe { next_create(device, info, allocator, swapchain) };
    if patched_differs && result != vk::Result::SUCCESS {
        result = unsafe { next_create(device, create_info, allocator, swapchain) };
        usage = unsafe { *create_info }.image_usage;
    }
    if result != vk::Result::SUCCESS && result != vk::Result::SUBOPTIMAL_KHR {
        return result;
    }
    if swapchain.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let info = unsafe { &*create_info };
    let readable = usage.contains(vk::ImageUsageFlags::TRANSFER_SRC);
    state::register_swapchain_shared(
        unsafe { *swapchain },
        crate::state::SwapchainTemplate {
            format: info.image_format.as_raw() as u32,
            extent: [info.image_extent.width, info.image_extent.height],
            usage: usage.as_raw(),
            readable,
            array_layers: info.image_array_layers.max(1),
            flags: info.flags.as_raw(),
        },
    );
    let object = Object::Swapchain(translate::swapchain(info));
    state::register_object_shared(
        device,
        ObjectKind::Swapchain,
        handle_of(unsafe { *swapchain }),
        object,
        ResourceEntry::Other,
    );
    result
}

fn safe_swapchain_usage(
    physical: vk::PhysicalDevice,
    info: &vk::SwapchainCreateInfoKHR<'_>,
) -> vk::ImageUsageFlags {
    let supported = state::surface_supported_usage_shared(physical, info.surface);
    let wanted = info.image_usage | vk::ImageUsageFlags::TRANSFER_SRC;
    match supported {
        Some(supported) if supported.contains(vk::ImageUsageFlags::TRANSFER_SRC) => wanted,
        Some(_) => info.image_usage,
        None => info.image_usage,
    }
}

pub unsafe extern "system" fn destroy_swapchain(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    let Some(next_destroy) = state::next_function(next.destroy_swapchain, "vkDestroySwapchainKHR")
    else {
        return;
    };
    let images = { state::unregister_swapchain_shared(swapchain) };
    {
        let _order = crate::order::submission_order();
        state::settle_resources(images.iter().copied());
    }
    unsafe { next_destroy(device, swapchain, allocator) };
    for image in images {
        state::destroy_resource_shared(ObjectKind::Image, image);
    }
    state::destroy_object_shared(ObjectKind::Swapchain, handle_of(swapchain));
}

pub unsafe extern "system" fn get_device_queue(
    device: vk::Device,
    queue_family_index: u32,
    queue_index: u32,
    queue: *mut vk::Queue,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.get_device_queue)(device, queue_family_index, queue_index, queue) };
    if queue.is_null() {
        return;
    }
    let handle = unsafe { *queue };
    state::register_queue_shared(
        handle,
        queue_family_index,
        queue_index,
        next,
        device.as_raw() as usize,
    );
}

pub unsafe extern "system" fn get_device_queue2(
    device: vk::Device,
    info: *const vk::DeviceQueueInfo2,
    queue: *mut vk::Queue,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    let Some(next_get) = state::next_function(next.get_device_queue2, "vkGetDeviceQueue2") else {
        return;
    };
    unsafe { next_get(device, info, queue) };
    if queue.is_null() || info.is_null() {
        return;
    }
    let handle = unsafe { *queue };
    let info = unsafe { &*info };
    state::register_queue_shared(
        handle,
        info.queue_family_index,
        info.queue_index,
        next,
        device.as_raw() as usize,
    );
}

fn kind_for_object_type(object_type: vk::ObjectType) -> Option<ObjectKind> {
    Some(match object_type {
        vk::ObjectType::BUFFER => ObjectKind::Buffer,
        vk::ObjectType::IMAGE => ObjectKind::Image,
        vk::ObjectType::IMAGE_VIEW => ObjectKind::ImageView,
        vk::ObjectType::SAMPLER => ObjectKind::Sampler,
        vk::ObjectType::SHADER_EXT => ObjectKind::Shader,
        vk::ObjectType::RENDER_PASS => ObjectKind::RenderPass,
        vk::ObjectType::FRAMEBUFFER => ObjectKind::Framebuffer,
        vk::ObjectType::DESCRIPTOR_SET_LAYOUT => ObjectKind::DescriptorSetLayout,
        vk::ObjectType::PIPELINE_LAYOUT => ObjectKind::PipelineLayout,
        vk::ObjectType::DESCRIPTOR_SET => ObjectKind::DescriptorSet,
        vk::ObjectType::SWAPCHAIN_KHR => ObjectKind::Swapchain,
        vk::ObjectType::COMMAND_BUFFER => ObjectKind::CommandBuffer,
        vk::ObjectType::DEVICE_MEMORY => ObjectKind::Memory,
        vk::ObjectType::SEMAPHORE => ObjectKind::Semaphore,
        _ => return None,
    })
}

fn name_object(object_type: vk::ObjectType, handle: u64, name: String) {
    if object_type == vk::ObjectType::PIPELINE {
        let handle = handle as usize;
        state::name_object_shared(ObjectKind::GraphicsPipeline, handle, name.clone());
        state::name_object_shared(ObjectKind::ComputePipeline, handle, name);
        return;
    }
    if let Some(kind) = kind_for_object_type(object_type) {
        state::name_object_shared(kind, handle as usize, name);
    }
}

pub unsafe extern "system" fn set_debug_utils_object_name(
    device: vk::Device,
    name_info: *const vk::DebugUtilsObjectNameInfoEXT<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_set) = next.set_debug_utils_object_name else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { next_set(device, name_info) };
    if result != vk::Result::SUCCESS || name_info.is_null() {
        return result;
    }
    let info = unsafe { &*name_info };
    if info.p_object_name.is_null() {
        return result;
    }
    let name = translate::c_string(info.p_object_name);
    if !state::tables().capturing() {
        return result;
    }
    name_object(info.object_type, info.object_handle, name);
    result
}

pub unsafe extern "system" fn debug_marker_set_object_name(
    device: vk::Device,
    name_info: *const vk::DebugMarkerObjectNameInfoEXT<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_set) = next.debug_marker_set_object_name else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { next_set(device, name_info) };
    if result != vk::Result::SUCCESS || name_info.is_null() {
        return result;
    }
    let info = unsafe { &*name_info };
    if info.p_object_name.is_null() {
        return result;
    }
    let object_type = match info.object_type {
        vk::DebugReportObjectTypeEXT::BUFFER => vk::ObjectType::BUFFER,
        vk::DebugReportObjectTypeEXT::IMAGE => vk::ObjectType::IMAGE,
        vk::DebugReportObjectTypeEXT::IMAGE_VIEW => vk::ObjectType::IMAGE_VIEW,
        vk::DebugReportObjectTypeEXT::SAMPLER => vk::ObjectType::SAMPLER,
        vk::DebugReportObjectTypeEXT::SHADER_MODULE => vk::ObjectType::SHADER_EXT,
        vk::DebugReportObjectTypeEXT::RENDER_PASS => vk::ObjectType::RENDER_PASS,
        vk::DebugReportObjectTypeEXT::FRAMEBUFFER => vk::ObjectType::FRAMEBUFFER,
        vk::DebugReportObjectTypeEXT::DESCRIPTOR_SET_LAYOUT => {
            vk::ObjectType::DESCRIPTOR_SET_LAYOUT
        }
        vk::DebugReportObjectTypeEXT::PIPELINE_LAYOUT => vk::ObjectType::PIPELINE_LAYOUT,
        vk::DebugReportObjectTypeEXT::PIPELINE => vk::ObjectType::PIPELINE,
        vk::DebugReportObjectTypeEXT::DESCRIPTOR_SET => vk::ObjectType::DESCRIPTOR_SET,
        vk::DebugReportObjectTypeEXT::COMMAND_BUFFER => vk::ObjectType::COMMAND_BUFFER,
        vk::DebugReportObjectTypeEXT::SWAPCHAIN_KHR => vk::ObjectType::SWAPCHAIN_KHR,
        vk::DebugReportObjectTypeEXT::DEVICE_MEMORY => vk::ObjectType::DEVICE_MEMORY,
        vk::DebugReportObjectTypeEXT::SEMAPHORE => vk::ObjectType::SEMAPHORE,
        _ => return result,
    };
    let name = translate::c_string(info.p_object_name);
    if !state::tables().capturing() {
        return result;
    }
    name_object(object_type, info.object, name);
    result
}

pub unsafe extern "system" fn get_swapchain_images(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    count: *mut u32,
    images: *mut vk::Image,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_get) = next.get_swapchain_images else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { next_get(device, swapchain, count, images) };
    if result != vk::Result::SUCCESS || images.is_null() || count.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let Some(template) = state::swapchain_template_shared(swapchain) else {
        state::warning_now("swapchain images queried for an unknown swapchain".to_owned());
        return result;
    };
    let format = vk::Format::from_raw(template.format as i32);
    let created = unsafe { std::slice::from_raw_parts(images, *count as usize) };
    for image in created {
        let handle = handle_of(*image);
        if state::object_known_shared(ObjectKind::Image, handle) {
            continue;
        }
        let object = Object::Image(lampas_model::vulkan::Image {
            extent: [template.extent[0], template.extent[1], 1],
            format: template.format,
            mip_levels: 1,
            array_layers: template.array_layers,
            samples: 1,
            usage: template.usage,
            flags: template.flags,
            tiling: vk::ImageTiling::OPTIMAL.as_raw() as u32,
            image_type: vk::ImageType::TYPE_2D.as_raw() as u32,
            sharing_mode: vk::SharingMode::EXCLUSIVE.as_raw() as u32,
            queue_families: Vec::new(),
            view_formats: Vec::new(),
            stencil_usage: None,
            external_handle_types: 0,
            initial_layout: vk::ImageLayout::UNDEFINED.as_raw() as u32,
            memory: lampas_model::vulkan::MemoryBinding::default(),
        });
        let pixel_format = translate::pixel_format(format);
        let aspects = pixel_format.map_or(lampas_model::vulkan::layout::ALL_ASPECTS, |format| {
            lampas_model::vulkan::layout::aspect_mask(format)
        });
        let joint = state::device_features_shared(device)
            .is_some_and(|features| !features.separate_depth_stencil_layouts)
            && pixel_format.is_some_and(lampas_image::PixelFormat::combines_depth_stencil);
        let entry = ResourceEntry::Image {
            device: device.as_raw() as usize,
            format: template.format,
            pixel_format,
            extent: [template.extent[0], template.extent[1], 1],
            mip_levels: 1,
            array_layers: template.array_layers,
            samples: 1,
            usage: 0,
            linear: false,
            sparse: false,
            layouts: tracked_layouts(
                1,
                template.array_layers,
                aspects,
                vk::ImageLayout::UNDEFINED.as_raw() as u32,
                joint,
            ),
            swapchain: true,
            readable: template.readable,
            sampled: true,
            mutable: false,
            owner: crate::state::Ownership::Unused,
        };
        let id = state::register_object_shared(device, ObjectKind::Image, handle, object, entry);
        state::register_swapchain_image_shared(swapchain, id);
    }
    let swapchain_id = state::object_id_of(ObjectKind::Swapchain, handle_of(swapchain));
    let image_count = unsafe { *count };
    state::update_object_shared(swapchain_id, |object| {
        if let Object::Swapchain(swapchain_object) = object {
            swapchain_object.image_count = image_count;
        }
    });
    result
}

pub unsafe extern "system" fn acquire_next_image(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    timeout: u64,
    semaphore: vk::Semaphore,
    fence: vk::Fence,
    image_index: *mut u32,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_acquire) = next.acquire_next_image else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { next_acquire(device, swapchain, timeout, semaphore, fence, image_index) };
    if result != vk::Result::SUCCESS && result != vk::Result::SUBOPTIMAL_KHR {
        return result;
    }
    if image_index.is_null() {
        return result;
    }
    let index = unsafe { *image_index };
    if !state::tables().capturing() {
        return result;
    }
    let semaphore = if semaphore.as_raw() == 0 {
        None
    } else {
        Some(state::object_id_of(
            ObjectKind::Semaphore,
            handle_of(semaphore),
        ))
    };
    let _order = crate::order::submission_order();
    let mut layer = state::layer();
    layer.record_acquire(swapchain, index, semaphore, false, None);
    result
}

pub unsafe extern "system" fn acquire_next_image2(
    device: vk::Device,
    acquire_info: *const vk::AcquireNextImageInfoKHR<'_>,
    image_index: *mut u32,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_acquire) = next.acquire_next_image2 else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { next_acquire(device, acquire_info, image_index) };
    if result != vk::Result::SUCCESS && result != vk::Result::SUBOPTIMAL_KHR {
        return result;
    }
    if image_index.is_null() || acquire_info.is_null() {
        return result;
    }
    let info = unsafe { &*acquire_info };
    let index = unsafe { *image_index };
    if !state::tables().capturing() {
        return result;
    }
    let semaphore = if info.semaphore.as_raw() == 0 {
        None
    } else {
        Some(state::object_id_of(
            ObjectKind::Semaphore,
            handle_of(info.semaphore),
        ))
    };
    let _order = crate::order::submission_order();
    let mut layer = state::layer();
    layer.record_acquire(
        info.swapchain,
        index,
        semaphore,
        info.device_mask != 0 && info.device_mask != 1,
        None,
    );
    result
}

pub unsafe extern "system" fn allocate_memory(
    device: vk::Device,
    allocate_info: *const vk::MemoryAllocateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    memory: *mut vk::DeviceMemory,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.allocate_memory)(device, allocate_info, allocator, memory) };
    if result != vk::Result::SUCCESS || memory.is_null() || allocate_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let info = unsafe { &*allocate_info };
    let created = unsafe { *memory };
    let object = Object::Memory(Memory {
        allocation_size: info.allocation_size,
        memory_type_index: info.memory_type_index,
        dedicated: dedicated_target(info.p_next),
    });
    state::register_object_shared(
        device,
        ObjectKind::Memory,
        handle_of(created),
        object,
        ResourceEntry::Other,
    );
    let id = state::object_id_of(ObjectKind::Memory, handle_of(created));
    tables()
        .memory_objects
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(
            id,
            crate::state::MemoryObject {
                handle: created.as_raw() as usize,
                device: device.as_raw() as usize,
                size: info.allocation_size,
                memory_type_index: info.memory_type_index,
            },
        );
    if memory_imported(info.p_next) {
        crate::writerproof::poison(id);
    }
    result
}

fn memory_imported(p_next: *const std::ffi::c_void) -> bool {
    [
        vk::StructureType::IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR.as_raw(),
        vk::StructureType::IMPORT_MEMORY_FD_INFO_KHR.as_raw(),
        vk::StructureType::IMPORT_MEMORY_WIN32_HANDLE_INFO_NV.as_raw(),
        vk::StructureType::IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID.as_raw(),
        vk::StructureType::IMPORT_MEMORY_ZIRCON_HANDLE_INFO_FUCHSIA.as_raw(),
        vk::StructureType::IMPORT_MEMORY_HOST_POINTER_INFO_EXT.as_raw(),
    ]
    .into_iter()
    .any(|structure_type| {
        unsafe { crate::ffi::chain_find::<std::ffi::c_void>(p_next, structure_type) }.is_some()
    })
}

fn poison_exported_memory(memory: vk::DeviceMemory) {
    if memory.as_raw() == 0 {
        return;
    }
    let id = state::object_id_or_none(ObjectKind::Memory, handle_of(memory));
    crate::writerproof::poison(id);
}

fn export_memory(memory: vk::DeviceMemory, export: impl FnOnce() -> vk::Result) -> vk::Result {
    if memory.is_null() {
        return export();
    }
    let _order = crate::order::submission_order();
    poison_exported_memory(memory);
    export()
}

pub unsafe extern "system" fn get_memory_win32_handle(
    device: vk::Device,
    info: *const vk::MemoryGetWin32HandleInfoKHR<'_>,
    handle: *mut isize,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(get) = next.get_memory_win32_handle else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    if info.is_null() {
        return unsafe { get(device, info, handle) };
    }
    export_memory(unsafe { (*info).memory }, || unsafe {
        get(device, info, handle)
    })
}

pub unsafe extern "system" fn get_memory_fd(
    device: vk::Device,
    info: *const vk::MemoryGetFdInfoKHR<'_>,
    fd: *mut std::ffi::c_int,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(get) = next.get_memory_fd else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    if info.is_null() {
        return unsafe { get(device, info, fd) };
    }
    export_memory(unsafe { (*info).memory }, || unsafe {
        get(device, info, fd)
    })
}

pub unsafe extern "system" fn get_memory_remote_address(
    device: vk::Device,
    info: *const vk::MemoryGetRemoteAddressInfoNV<'_>,
    address: *mut std::ffi::c_void,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(get) = next.get_memory_remote_address else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    if info.is_null() {
        return unsafe { get(device, info, address) };
    }
    export_memory(unsafe { (*info).memory }, || unsafe {
        get(device, info, address)
    })
}

fn dedicated_target(p_next: *const std::ffi::c_void) -> Option<DedicatedMemory> {
    let pointer = unsafe {
        crate::ffi::chain_find::<vk::MemoryDedicatedAllocateInfo<'_>>(
            p_next,
            vk::StructureType::MEMORY_DEDICATED_ALLOCATE_INFO.as_raw(),
        )
    }?;
    let dedicated = unsafe { &*pointer };
    let candidate = if dedicated.buffer.as_raw() != 0 {
        Some((ObjectKind::Buffer, handle_of(dedicated.buffer)))
    } else if dedicated.image.as_raw() != 0 {
        Some((ObjectKind::Image, handle_of(dedicated.image)))
    } else {
        None
    }?;
    state::object_known_shared(candidate.0, candidate.1).then(|| match candidate.0 {
        ObjectKind::Buffer => {
            DedicatedMemory::Buffer(state::object_id_of(candidate.0, candidate.1))
        }
        _ => DedicatedMemory::Image(state::object_id_of(candidate.0, candidate.1)),
    })
}

pub unsafe extern "system" fn free_memory(
    device: vk::Device,
    memory: vk::DeviceMemory,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    {
        let _order = crate::order::submission_order();
        state::settle_memory(handle_of(memory));
    }
    let sweep = if let Some(id) = state::tables()
        .handles()
        .id(ObjectKind::Memory, handle_of(memory))
    {
        crate::hostwrite::finish_memory(id)
    } else {
        crate::watch::Sweep::empty()
    };
    {
        let mut table = state::tables().memory_maps_write();
        unsafe { (next.free_memory)(device, memory, allocator) };
        state::forget_memory_map_locked(&mut table, memory);
    }
    if !sweep.is_empty() {
        let _order = crate::order::submission_order();
        state::layer().commit_sweep(sweep);
    }
    if state::object_known_shared(ObjectKind::Memory, handle_of(memory)) {
        let id = state::object_id_of(ObjectKind::Memory, handle_of(memory));
        state::forget_memory_writes_shared(id);
        crate::writerproof::forget(id);
        tables()
            .memory_objects
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&id);
    }
    state::destroy_object_shared(ObjectKind::Memory, handle_of(memory));
}

pub unsafe extern "system" fn bind_buffer_memory(
    device: vk::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(bind) = next.bind_buffer_memory else {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    };
    let result = unsafe { bind(device, buffer, memory, offset) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let bound = buffer;
    let buffer_id = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    let memory_id = state::object_id_of(ObjectKind::Memory, handle_of(memory));
    note_bda_binding(buffer_id, memory_id);
    if !state::tables().capturing() {
        return result;
    }
    let size = buffer_memory_size(&next, device, buffer);
    state::bind_memory_shared(buffer_id, memory_id, offset, size);
    state::probe_buffer_address_shared(device, bound);
    result
}

fn note_bda_binding(buffer: lampas_core::ObjectId, memory: lampas_core::ObjectId) {
    let usage = match state::object_clone_of(buffer) {
        Some(Object::Buffer(object)) => object.usage,
        _ => 0,
    };
    if usage & vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw() != 0 {
        crate::writerproof::note_bda_binding(memory);
    }
}

pub unsafe extern "system" fn bind_image_memory(
    device: vk::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(bind) = next.bind_image_memory else {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    };
    let result = unsafe { bind(device, image, memory, offset) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let size = image_memory_size(&next, device, image);
    let image = state::object_id_of(ObjectKind::Image, handle_of(image));
    let memory = state::object_id_of(ObjectKind::Memory, handle_of(memory));
    state::bind_memory_shared(image, memory, offset, size);
    state::probe_linear_image_shared(device, image);
    result
}

pub unsafe extern "system" fn bind_buffer_memory2(
    device: vk::Device,
    bind_count: u32,
    binds: *const vk::BindBufferMemoryInfo<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(bind_all) = next.bind_buffer_memory2 else {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    };
    let result = unsafe { bind_all(device, bind_count, binds) };
    if result != vk::Result::SUCCESS || binds.is_null() {
        return result;
    }
    let binds = unsafe { std::slice::from_raw_parts(binds, bind_count as usize) };
    for bind in binds {
        let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(bind.buffer));
        let memory = state::object_id_of(ObjectKind::Memory, handle_of(bind.memory));
        note_bda_binding(buffer, memory);
        if !state::tables().capturing() {
            continue;
        }
        let size = buffer_memory_size(&next, device, bind.buffer);
        state::bind_memory_shared(buffer, memory, bind.memory_offset, size);
        state::probe_buffer_address_shared(device, bind.buffer);
    }
    result
}

pub unsafe extern "system" fn bind_image_memory2(
    device: vk::Device,
    bind_count: u32,
    binds: *const vk::BindImageMemoryInfo<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(bind_all) = next.bind_image_memory2 else {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    };
    let result = unsafe { bind_all(device, bind_count, binds) };
    if result != vk::Result::SUCCESS || binds.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let binds = unsafe { std::slice::from_raw_parts(binds, bind_count as usize) };
    for bind in binds {
        let size = image_memory_size(&next, device, bind.image);
        let image = state::object_id_of(ObjectKind::Image, handle_of(bind.image));
        let memory = state::object_id_of(ObjectKind::Memory, handle_of(bind.memory));
        state::bind_memory_shared(image, memory, bind.memory_offset, size);
        state::probe_linear_image_shared(device, image);
    }
    result
}

pub unsafe extern "system" fn map_memory(
    device: vk::Device,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    flags: vk::MemoryMapFlags,
    data: *mut *mut std::ffi::c_void,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.map_memory)(device, memory, offset, size, flags, data) };
    if result == vk::Result::SUCCESS && !data.is_null() && state::tables().capturing() {
        let effective = state::record_memory_map(memory, offset, size, unsafe { *data });
        unsafe {
            *data = effective;
        }
    }
    result
}

pub unsafe extern "system" fn map_memory2(
    device: vk::Device,
    info: *const vk::MemoryMapInfoKHR<'_>,
    data: *mut *mut std::ffi::c_void,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(map) = next.map_memory2 else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { map(device, info, data) };
    if result != vk::Result::SUCCESS || info.is_null() || data.is_null() {
        return result;
    }
    if state::tables().capturing() {
        let info = unsafe { &*info };
        let effective =
            state::record_memory_map(info.memory, info.offset, info.size, unsafe { *data });
        unsafe {
            *data = effective;
        }
    }
    result
}

pub unsafe extern "system" fn unmap_memory(device: vk::Device, memory: vk::DeviceMemory) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    finish_unmap(device, memory, |device, memory| unsafe {
        (next.unmap_memory)(device, memory)
    });
}

fn finish_unmap(
    device: vk::Device,
    memory: vk::DeviceMemory,
    driver: impl FnOnce(vk::Device, vk::DeviceMemory),
) {
    let sweep = if let Some(id) = state::tables()
        .handles()
        .id(ObjectKind::Memory, handle_of(memory))
    {
        crate::hostwrite::finish_memory(id)
    } else {
        crate::watch::Sweep::empty()
    };
    {
        let mut table = state::tables().memory_maps_write();
        driver(device, memory);
        if state::tables().capturing() {
            state::forget_memory_map_locked(&mut table, memory);
        }
    }
    if !sweep.is_empty() {
        let _order = crate::order::submission_order();
        state::layer().commit_sweep(sweep);
    }
}

pub unsafe extern "system" fn unmap_memory2(
    device: vk::Device,
    info: *const vk::MemoryUnmapInfoKHR<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(unmap) = next.unmap_memory2 else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    if info.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let memory = unsafe { (*info).memory };
    let sweep = if let Some(id) = state::tables()
        .handles()
        .id(ObjectKind::Memory, handle_of(memory))
    {
        crate::hostwrite::finish_memory(id)
    } else {
        crate::watch::Sweep::empty()
    };
    let result = unsafe { unmap(device, info) };
    if result == vk::Result::SUCCESS && state::tables().capturing() {
        let mut table = state::tables().memory_maps_write();
        state::forget_memory_map_locked(&mut table, memory);
    }
    if !sweep.is_empty() {
        let _order = crate::order::submission_order();
        state::layer().commit_sweep(sweep);
    }
    result
}

pub unsafe extern "system" fn flush_mapped_memory_ranges(
    device: vk::Device,
    count: u32,
    ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if !ranges.is_null() && count != 0 {
        let _order = crate::order::submission_order();
        state::layer().scan_watches();
    }
    unsafe { (next.flush_mapped_memory_ranges)(device, count, ranges) }
}

pub unsafe extern "system" fn invalidate_mapped_memory_ranges(
    device: vk::Device,
    count: u32,
    ranges: *const vk::MappedMemoryRange<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.invalidate_mapped_memory_ranges)(device, count, ranges) };
    if result != vk::Result::SUCCESS || ranges.is_null() || count == 0 {
        return result;
    }
    let _order = crate::order::submission_order();
    state::layer().scan_watches();
    result
}

pub unsafe extern "system" fn create_semaphore(
    device: vk::Device,
    create_info: *const vk::SemaphoreCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    semaphore: *mut vk::Semaphore,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_semaphore)(device, create_info, allocator, semaphore) };
    if result != vk::Result::SUCCESS || semaphore.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let timeline = translate::timeline_value(unsafe { &*create_info });
    let object = Object::Semaphore(Semaphore {
        timeline: timeline.is_some(),
        initial_value: timeline.unwrap_or(0),
    });
    state::register_object_shared(
        device,
        ObjectKind::Semaphore,
        handle_of(unsafe { *semaphore }),
        object,
        ResourceEntry::Other,
    );
    result
}

pub unsafe extern "system" fn destroy_semaphore(
    device: vk::Device,
    semaphore: vk::Semaphore,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_semaphore)(device, semaphore, allocator) };
    state::destroy_object_shared(ObjectKind::Semaphore, handle_of(semaphore));
}

pub unsafe extern "system" fn create_command_pool(
    device: vk::Device,
    create_info: *const vk::CommandPoolCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    command_pool: *mut vk::CommandPool,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result =
        unsafe { (next.create_command_pool)(device, create_info, allocator, command_pool) };
    if result != vk::Result::SUCCESS || command_pool.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let info = unsafe { &*create_info };
    state::register_object_shared(
        device,
        ObjectKind::CommandPool,
        handle_of(unsafe { *command_pool }),
        Object::CommandPool(CommandPool {
            flags: info.flags.as_raw(),
            queue_family: info.queue_family_index,
        }),
        ResourceEntry::Other,
    );
    result
}

pub unsafe extern "system" fn destroy_command_pool(
    device: vk::Device,
    command_pool: vk::CommandPool,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_command_pool)(device, command_pool, allocator) };
    state::destroy_command_pool_shared(handle_of(command_pool));
}

pub unsafe extern "system" fn create_query_pool(
    device: vk::Device,
    create_info: *const vk::QueryPoolCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    query_pool: *mut vk::QueryPool,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_query_pool)(device, create_info, allocator, query_pool) };
    if result != vk::Result::SUCCESS || query_pool.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let info = unsafe { &*create_info };
    let kind = match info.query_type {
        vk::QueryType::OCCLUSION => QueryKind::Occlusion,
        vk::QueryType::PIPELINE_STATISTICS => QueryKind::PipelineStatistics,
        vk::QueryType::TIMESTAMP => QueryKind::Timestamp,
        vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT => QueryKind::TransformFeedback,
        vk::QueryType::PERFORMANCE_QUERY_KHR => QueryKind::Performance,
        _ => QueryKind::Other,
    };
    state::register_object_shared(
        device,
        ObjectKind::QueryPool,
        handle_of(unsafe { *query_pool }),
        Object::QueryPool(lampas_model::vulkan::QueryPool {
            kind,
            query_type: info.query_type.as_raw() as u32,
            count: info.query_count,
            statistics: info.pipeline_statistics.as_raw(),
        }),
        ResourceEntry::Pool {
            device: device.as_raw() as usize,
        },
    );
    result
}

pub unsafe extern "system" fn destroy_query_pool(
    device: vk::Device,
    query_pool: vk::QueryPool,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_query_pool)(device, query_pool, allocator) };
    state::destroy_object_shared(ObjectKind::QueryPool, handle_of(query_pool));
}

pub unsafe extern "system" fn get_query_pool_results(
    device: vk::Device,
    query_pool: vk::QueryPool,
    first: u32,
    count: u32,
    data_size: usize,
    data: *mut std::ffi::c_void,
    stride: vk::DeviceSize,
    flags: vk::QueryResultFlags,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe {
        (next.get_query_pool_results)(
            device, query_pool, first, count, data_size, data, stride, flags,
        )
    };
    if !state::tables().capturing() || count == 0 {
        return result;
    }
    if result != vk::Result::SUCCESS && result != vk::Result::NOT_READY {
        state::warning_now(format!(
            "vkGetQueryPoolResults of query pool 0x{:x} returned {result:?}, so the results of queries {first}..{} were not recorded",
            query_pool.as_raw(),
            first.saturating_add(count)
        ));
        return result;
    }
    if data.is_null() {
        state::warning_now(format!(
            "vkGetQueryPoolResults of query pool 0x{:x} wrote the results of queries {first}..{} to a null pointer, so nothing was recorded",
            query_pool.as_raw(),
            first.saturating_add(count)
        ));
        return result;
    }
    if stride == 0 && count > 1 {
        state::warning_now(format!(
            "vkGetQueryPoolResults of query pool 0x{:x} read {count} results starting at query {first} with stride 0, which cannot hold more than one result, so nothing was recorded",
            query_pool.as_raw()
        ));
        return result;
    }
    let availability = flags.contains(vk::QueryResultFlags::WITH_AVAILABILITY)
        || flags.contains(vk::QueryResultFlags::WITH_STATUS_KHR);
    if result == vk::Result::NOT_READY && !availability {
        state::warning_now(format!(
            "vkGetQueryPoolResults of query pool 0x{:x} returned VK_NOT_READY without VK_QUERY_RESULT_WITH_AVAILABILITY_BIT or VK_QUERY_RESULT_WITH_STATUS_BIT_KHR, so which of the {count} results starting at query {first} are available is unknown and none were recorded",
            query_pool.as_raw()
        ));
        return result;
    }
    let id = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
    let mut layer = state::layer();
    layer.record_query_results(
        id,
        device.as_raw() as usize,
        first,
        count,
        data_size,
        data,
        stride,
        flags,
    );
    result
}

pub unsafe extern "system" fn create_event(
    device: vk::Device,
    create_info: *const vk::EventCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    event: *mut vk::Event,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_event)(device, create_info, allocator, event) };
    if result != vk::Result::SUCCESS || event.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let flags = if create_info.is_null() {
        0
    } else {
        unsafe { (*create_info).flags.as_raw() }
    };
    state::register_object_shared(
        device,
        ObjectKind::Event,
        handle_of(unsafe { *event }),
        Object::Event(lampas_model::vulkan::EventObject { flags }),
        ResourceEntry::Other,
    );
    result
}

pub unsafe extern "system" fn destroy_event(
    device: vk::Device,
    event: vk::Event,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_event)(device, event, allocator) };
    state::destroy_object_shared(ObjectKind::Event, handle_of(event));
}

pub unsafe extern "system" fn create_acceleration_structure(
    device: vk::Device,
    create_info: *const vk::AccelerationStructureCreateInfoKHR<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    structure: *mut vk::AccelerationStructureKHR,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(create) = state::next_function(
        next.create_acceleration_structure,
        "vkCreateAccelerationStructureKHR",
    ) else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { create(device, create_info, allocator, structure) };
    if result != vk::Result::SUCCESS || structure.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let created = unsafe { *structure };
    let object =
        Object::AccelerationStructure(translate::acceleration_structure(unsafe { &*create_info }));
    state::register_object_shared(
        device,
        ObjectKind::AccelerationStructure,
        handle_of(created),
        object,
        ResourceEntry::Other,
    );
    result
}

pub unsafe extern "system" fn create_acceleration_structure2(
    device: vk::Device,
    create_info: *const crate::address::AccelerationStructureCreateInfo2,
    allocator: *const vk::AllocationCallbacks<'_>,
    structure: *mut vk::AccelerationStructureKHR,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(create) = state::next_function(
        next.create_acceleration_structure2,
        "vkCreateAccelerationStructure2KHR",
    ) else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { create(device, create_info, allocator, structure) };
    if result != vk::Result::SUCCESS || structure.is_null() || create_info.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let created = unsafe { *structure };
    let info = unsafe { &*create_info };
    let slice = crate::emit::transfer::resolve_slice(
        info.address_range.address,
        "vkCreateAccelerationStructure2KHR",
    );
    let (backing, backing_offset) = match slice {
        Some(slice) if slice.buffer.is_none() => (None, 0),
        Some(slice) => (Some(slice.buffer), slice.offset),
        None => (None, 0),
    };
    let object = Object::AccelerationStructure(lampas_model::vulkan::AccelerationStructure {
        kind: info.ty.as_raw() as u32,
        size: info.address_range.size,
        flags: info.create_flags.as_raw(),
        device_address: 0,
        backing,
        backing_offset,
    });
    state::register_object_shared(
        device,
        ObjectKind::AccelerationStructure,
        handle_of(created),
        object,
        ResourceEntry::Other,
    );
    result
}

pub unsafe extern "system" fn destroy_acceleration_structure(
    device: vk::Device,
    structure: vk::AccelerationStructureKHR,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    let Some(destroy) = state::next_function(
        next.destroy_acceleration_structure,
        "vkDestroyAccelerationStructureKHR",
    ) else {
        return;
    };
    unsafe { destroy(device, structure, allocator) };
    state::destroy_object_shared(ObjectKind::AccelerationStructure, handle_of(structure));
}

pub unsafe extern "system" fn get_acceleration_structure_device_address(
    device: vk::Device,
    info: *const vk::AccelerationStructureDeviceAddressInfoKHR<'_>,
) -> vk::DeviceAddress {
    let Some(next) = state::device_next(device) else {
        return 0;
    };
    let Some(address_of) = state::next_function(
        next.get_acceleration_structure_device_address,
        "vkGetAccelerationStructureDeviceAddressKHR",
    ) else {
        return 0;
    };
    let address = unsafe { address_of(device, info) };
    let Some(info) = (unsafe { info.as_ref() }) else {
        return address;
    };
    if !state::tables().capturing() || info.acceleration_structure.is_null() {
        return address;
    }
    let id = state::object_id_of(
        ObjectKind::AccelerationStructure,
        handle_of(info.acceleration_structure),
    );
    state::set_acceleration_structure_address_shared(id, address);
    address
}

pub unsafe extern "system" fn get_buffer_device_address(
    device: vk::Device,
    info: *const vk::BufferDeviceAddressInfo<'_>,
) -> vk::DeviceAddress {
    let Some(next) = state::device_next(device) else {
        return 0;
    };
    let Some(address_of) =
        state::next_function(next.get_buffer_device_address, "vkGetBufferDeviceAddress")
    else {
        return 0;
    };
    let address = unsafe { address_of(device, info) };
    let Some(info) = (unsafe { info.as_ref() }) else {
        return address;
    };
    if !state::tables().capturing() || info.buffer.is_null() {
        return address;
    }
    state::register_buffer_address_shared(handle_of(info.buffer), address);
    address
}

pub unsafe extern "system" fn create_ray_tracing_pipelines(
    device: vk::Device,
    deferred_operation: vk::DeferredOperationKHR,
    pipeline_cache: vk::PipelineCache,
    count: u32,
    create_infos: *const vk::RayTracingPipelineCreateInfoKHR<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    pipelines: *mut vk::Pipeline,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(create) = state::next_function(
        next.create_ray_tracing_pipelines,
        "vkCreateRayTracingPipelinesKHR",
    ) else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe {
        create(
            device,
            deferred_operation,
            pipeline_cache,
            count,
            create_infos,
            allocator,
            pipelines,
        )
    };
    let completed = matches!(
        result,
        vk::Result::SUCCESS | vk::Result::OPERATION_NOT_DEFERRED_KHR
    );
    if !completed || pipelines.is_null() || create_infos.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    if !deferred_operation.is_null() {
        state::blocker_now(
            "vkCreateRayTracingPipelinesKHR used a deferred operation, which lampas cannot replay"
                .to_owned(),
        );
    }
    let infos = unsafe { std::slice::from_raw_parts(create_infos, count as usize) };
    let created = unsafe { std::slice::from_raw_parts(pipelines, count as usize) };
    for (info, pipeline) in infos.iter().zip(created.iter()) {
        if pipeline.is_null() {
            continue;
        }
        if !info.p_library_interface.is_null() {
            state::blocker_now(
                "vkCreateRayTracingPipelinesKHR split a pipeline library into a deferred host build, which lampas cannot replay"
                    .to_owned(),
            );
        }
        let object = Object::RayTracingPipeline(translate::ray_tracing_pipeline(info));
        state::register_object_shared(
            device,
            ObjectKind::RayTracingPipeline,
            handle_of(*pipeline),
            object,
            ResourceEntry::Other,
        );
    }
    result
}

pub unsafe extern "system" fn get_ray_tracing_shader_group_handles(
    device: vk::Device,
    pipeline: vk::Pipeline,
    first_group: u32,
    group_count: u32,
    data_size: usize,
    data: *mut std::ffi::c_void,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(handles) = state::next_function(
        next.get_ray_tracing_shader_group_handles,
        "vkGetRayTracingShaderGroupHandlesKHR",
    ) else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { handles(device, pipeline, first_group, group_count, data_size, data) };
    if !state::tables().capturing()
        || result != vk::Result::SUCCESS
        || data.is_null()
        || data_size == 0
    {
        return result;
    }
    let id = state::object_id_of(ObjectKind::RayTracingPipeline, handle_of(pipeline));
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), data_size) };
    state::record_shader_group_handles_shared(id, first_group, group_count, bytes.to_vec());
    result
}

pub unsafe extern "system" fn get_ray_tracing_capture_replay_shader_group_handles(
    device: vk::Device,
    pipeline: vk::Pipeline,
    first_group: u32,
    group_count: u32,
    data_size: usize,
    data: *mut std::ffi::c_void,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(handles) = state::next_function(
        next.get_ray_tracing_capture_replay_shader_group_handles,
        "vkGetRayTracingCaptureReplayShaderGroupHandlesKHR",
    ) else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { handles(device, pipeline, first_group, group_count, data_size, data) };
    if state::tables().capturing() {
        state::blocker_now(
            "vkGetRayTracingCaptureReplayShaderGroupHandlesKHR asks for capture replay handles, which lampas cannot rebuild"
                .to_owned(),
        );
    }
    result
}

pub unsafe extern "system" fn build_acceleration_structures(
    device: vk::Device,
    deferred_operation: vk::DeferredOperationKHR,
    build_count: u32,
    build_infos: *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    ranges: *const *const vk::AccelerationStructureBuildRangeInfoKHR,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(build) = state::next_function(
        next.build_acceleration_structures,
        "vkBuildAccelerationStructuresKHR",
    ) else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { build(device, deferred_operation, build_count, build_infos, ranges) };
    if state::tables().capturing() {
        state::blocker_now(
            "vkBuildAccelerationStructuresKHR built acceleration structures outside a command buffer, which lampas cannot replay"
                .to_owned(),
        );
    }
    result
}

pub unsafe extern "system" fn copy_acceleration_structure(
    device: vk::Device,
    deferred_operation: vk::DeferredOperationKHR,
    info: *const vk::CopyAccelerationStructureInfoKHR<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(copy) = state::next_function(
        next.copy_acceleration_structure,
        "vkCopyAccelerationStructureKHR",
    ) else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { copy(device, deferred_operation, info) };
    if state::tables().capturing() {
        state::blocker_now(
            "vkCopyAccelerationStructureKHR copied acceleration structures outside a command buffer, which lampas cannot replay"
                .to_owned(),
        );
    }
    result
}

pub unsafe extern "system" fn copy_acceleration_structure_to_memory(
    device: vk::Device,
    deferred_operation: vk::DeferredOperationKHR,
    info: *const vk::CopyAccelerationStructureToMemoryInfoKHR<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(copy) = state::next_function(
        next.copy_acceleration_structure_to_memory,
        "vkCopyAccelerationStructureToMemoryKHR",
    ) else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { copy(device, deferred_operation, info) };
    if state::tables().capturing() {
        state::blocker_now(
            "vkCopyAccelerationStructureToMemoryKHR serialized an acceleration structure, which lampas cannot rebuild"
                .to_owned(),
        );
    }
    result
}

pub unsafe extern "system" fn copy_memory_to_acceleration_structure(
    device: vk::Device,
    deferred_operation: vk::DeferredOperationKHR,
    info: *const vk::CopyMemoryToAccelerationStructureInfoKHR<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(copy) = state::next_function(
        next.copy_memory_to_acceleration_structure,
        "vkCopyMemoryToAccelerationStructureKHR",
    ) else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { copy(device, deferred_operation, info) };
    if state::tables().capturing() {
        state::blocker_now(
            "vkCopyMemoryToAccelerationStructureKHR deserialized an acceleration structure, which lampas cannot rebuild"
                .to_owned(),
        );
    }
    result
}
