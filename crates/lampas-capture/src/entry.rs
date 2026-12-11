use std::ffi::{CStr, c_char, c_void};

use ash::vk::{self, Handle};
use lampas_model::Record;
use lampas_model::vulkan::{CaptureInfo, DeviceInfo, InstanceInfo};

use crate::ffi::{
    LAYER_NEGOTIATE_INTERFACE_STRUCT, LOADER_LAYER_INTERFACE_VERSION, NegotiateLayerInterface,
    advance_device_link, advance_instance_link, find_device_link, find_instance_link,
    instance_function,
};
use crate::state::{self, DeviceData};

pub fn initialize() {
    crate::abi::verify();
    crate::clock::calibrate();
    crate::finalize::register_exit();
    drop(state::layer());
}

fn as_entry(pointer: *const ()) -> vk::PFN_vkVoidFunction {
    Some(unsafe { std::mem::transmute::<*const (), unsafe extern "system" fn()>(pointer) })
}

#[unsafe(export_name = "vkNegotiateLoaderLayerInterfaceVersion")]
pub unsafe extern "system" fn negotiate_loader_layer_interface_version(
    negotiate: *mut NegotiateLayerInterface,
) -> vk::Result {
    if negotiate.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    initialize();
    let interface = unsafe { &mut *negotiate };
    if interface.s_type != LAYER_NEGOTIATE_INTERFACE_STRUCT {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    interface.loader_layer_interface_version = LOADER_LAYER_INTERFACE_VERSION;
    interface.get_instance_proc_addr = Some(get_instance_proc_addr);
    interface.get_device_proc_addr = Some(get_device_proc_addr);
    interface.get_physical_device_proc_addr = Some(layer_get_physical_device_proc_addr);
    vk::Result::SUCCESS
}

unsafe extern "system" fn layer_get_physical_device_proc_addr(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if instance.is_null() || name.is_null() {
        return None;
    }
    let next = state::instance_next(instance)?;
    let next_physical_device = next.get_physical_device_proc_addr?;
    unsafe { next_physical_device(instance, name) }
}

#[unsafe(export_name = "vkGetInstanceProcAddr")]
pub unsafe extern "system" fn get_instance_proc_addr(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if name.is_null() {
        return None;
    }
    initialize();
    if let Some(entry) = pre_instance_entry(name) {
        return Some(entry);
    }
    if instance.as_raw() == 0 {
        return None;
    }
    let next = state::instance_next(instance)?;
    let next_pointer = unsafe { (next.get_instance_proc_addr)(instance, name) };
    next_pointer?;
    instance_entry(name)
        .or_else(|| crate::dispatch::device_entry(name))
        .or(next_pointer)
}

fn pre_instance_entry(name: *const c_char) -> vk::PFN_vkVoidFunction {
    let name = unsafe { CStr::from_ptr(name) };
    match name.to_bytes() {
        b"vkCreateInstance" => as_entry(create_instance as *const ()),
        b"vkEnumerateInstanceExtensionProperties" => {
            as_entry(enumerate_instance_extension_properties as *const ())
        }
        b"vkGetInstanceProcAddr" => as_entry(get_instance_proc_addr as *const ()),
        _ => None,
    }
}

fn instance_entry(name: *const c_char) -> vk::PFN_vkVoidFunction {
    let name = unsafe { CStr::from_ptr(name) };
    match name.to_bytes() {
        b"vkDestroyInstance" => as_entry(destroy_instance as *const ()),
        b"vkEnumeratePhysicalDevices" => as_entry(enumerate_physical_devices as *const ()),
        b"vkGetPhysicalDeviceProperties" => as_entry(get_physical_device_properties as *const ()),
        b"vkGetPhysicalDeviceProperties2" | b"vkGetPhysicalDeviceProperties2KHR" => {
            as_entry(get_physical_device_properties2 as *const ())
        }
        b"vkGetPhysicalDeviceMemoryProperties" => {
            as_entry(get_physical_device_memory_properties as *const ())
        }
        b"vkGetPhysicalDeviceMemoryProperties2" | b"vkGetPhysicalDeviceMemoryProperties2KHR" => {
            as_entry(get_physical_device_memory_properties2 as *const ())
        }
        b"vkGetPhysicalDeviceQueueFamilyProperties" => {
            as_entry(get_physical_device_queue_family_properties as *const ())
        }
        b"vkGetPhysicalDeviceQueueFamilyProperties2"
        | b"vkGetPhysicalDeviceQueueFamilyProperties2KHR" => {
            as_entry(get_physical_device_queue_family_properties2 as *const ())
        }
        b"vkCreateDevice" => as_entry(create_device as *const ()),
        b"vkGetDeviceProcAddr" => as_entry(get_device_proc_addr as *const ()),
        b"vkGetInstanceProcAddr" => as_entry(get_instance_proc_addr as *const ()),
        _ => None,
    }
}

#[unsafe(export_name = "vkGetDeviceProcAddr")]
pub unsafe extern "system" fn get_device_proc_addr(
    device: vk::Device,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if name.is_null() {
        return None;
    }
    initialize();
    let next = state::device_next(device)?;
    let next_pointer = unsafe { (next.get_device_proc_addr)(device, name) };
    next_pointer?;
    crate::dispatch::device_entry(name).or(next_pointer)
}

#[unsafe(export_name = "vkCreateInstance")]
pub unsafe extern "system" fn create_instance(
    create_info: *const vk::InstanceCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    instance: *mut vk::Instance,
) -> vk::Result {
    if create_info.is_null() || instance.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let next_pointer = unsafe { (*create_info).p_next };
    let Some(link) = (unsafe { find_instance_link(next_pointer) }) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let link = unsafe { &*link };
    let Some(next_get_instance_proc_addr) = link.next_get_instance_proc_addr else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let next_get_physical_device_proc_addr = link.next_get_physical_device_proc_addr;
    let next_create: unsafe extern "system" fn(
        *const vk::InstanceCreateInfo<'_>,
        *const vk::AllocationCallbacks<'_>,
        *mut vk::Instance,
    ) -> vk::Result = unsafe {
        instance_function(
            next_get_instance_proc_addr,
            vk::Instance::null(),
            c"vkCreateInstance",
        )
    };
    unsafe { advance_instance_link(next_pointer) };
    let result = unsafe { next_create(create_info, allocator, instance) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let created = unsafe { *instance };
    let info = unsafe { &*create_info };
    let api_version = application_api_version(info);
    let next = unsafe {
        crate::ffi::InstanceNext::load(
            next_get_instance_proc_addr,
            next_get_physical_device_proc_addr,
            created,
        )
    };
    state::register_instance_shared(created, next, api_version);
    state::tables().push_meta_record(Record::Instance(InstanceInfo {
        api_version,
        enabled_layers: crate::translate::instance_layers(info),
        enabled_extensions: crate::translate::instance_extensions(info),
    }));
    state::tables().push_meta_record(Record::CaptureInfo(capture_info(info)));
    result
}

fn application_api_version(info: &vk::InstanceCreateInfo<'_>) -> u32 {
    if info.p_application_info.is_null() {
        vk::API_VERSION_1_0
    } else {
        unsafe { (*info.p_application_info).api_version }
    }
}

fn capture_info(info: &vk::InstanceCreateInfo<'_>) -> CaptureInfo {
    let application = if info.p_application_info.is_null() {
        None
    } else {
        Some(unsafe { &*info.p_application_info })
    };
    let (app_name, app_version, engine_name, engine_version) = match application {
        Some(application) => (
            crate::translate::c_string(application.p_application_name),
            application.application_version,
            crate::translate::c_string(application.p_engine_name),
            application.engine_version,
        ),
        None => (String::new(), 0, String::new(), 0),
    };
    let started = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    CaptureInfo {
        tool_version: lampas_core::VERSION.to_owned(),
        api_version: application_api_version(info),
        app_name,
        app_version,
        engine_name,
        engine_version,
        started_unix_seconds: started,
        process_id: std::process::id(),
        executable: std::env::current_exe()
            .map(|path| path.display().to_string())
            .unwrap_or_default(),
    }
}

pub unsafe extern "system" fn destroy_instance(
    instance: vk::Instance,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    crate::finalize::join();
    let next = state::instance_next(instance);
    if let Some(next) = next {
        unsafe { (next.destroy_instance)(instance, allocator) };
    }
    state::unregister_instance_shared(instance);
}

pub unsafe extern "system" fn enumerate_physical_devices(
    instance: vk::Instance,
    count: *mut u32,
    devices: *mut vk::PhysicalDevice,
) -> vk::Result {
    let Some(next) = state::instance_next(instance) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.enumerate_physical_devices)(instance, count, devices) };
    if result == vk::Result::SUCCESS && !count.is_null() && !devices.is_null() {
        let slice = unsafe { std::slice::from_raw_parts(devices, *count as usize) };
        state::register_physical_devices_shared(instance, slice.iter().copied());
    }
    result
}

fn record_properties(
    physical_device: vk::PhysicalDevice,
    properties: &vk::PhysicalDeviceProperties,
) {
    let name = crate::translate::c_string(properties.device_name.as_ptr());
    let vendor_id = properties.vendor_id;
    let device_id = properties.device_id;
    let driver_version = properties.driver_version;
    let device_type = properties.device_type.as_raw() as u32;
    let api_version = properties.api_version;
    let limits = properties.limits;
    state::update_physical_device_shared(physical_device, |data| {
        let changed = data.name != name
            || data.vendor_id != vendor_id
            || data.device_id != device_id
            || data.driver_version != driver_version
            || data.device_type != device_type
            || data.api_version != api_version
            || data.query_period != limits.timestamp_period;
        data.name = name;
        data.vendor_id = vendor_id;
        data.device_id = device_id;
        data.driver_version = driver_version;
        data.device_type = device_type;
        data.api_version = api_version;
        data.query_period = limits.timestamp_period;
        data.noncoherent_atom = limits.non_coherent_atom_size.max(1);
        changed
    });
}

fn record_memory_properties(
    physical_device: vk::PhysicalDevice,
    properties: &vk::PhysicalDeviceMemoryProperties,
) {
    let heaps = crate::translate::memory_heaps(properties);
    let types = crate::translate::memory_types(properties);
    state::update_physical_device_shared(physical_device, |data| {
        let changed = data.memory_heaps != heaps || data.memory_types != types;
        data.memory_heaps = heaps;
        data.memory_types = types;
        changed
    });
}

fn record_queue_families(
    physical_device: vk::PhysicalDevice,
    families: &[vk::QueueFamilyProperties],
) {
    let translated = crate::translate::queue_family_properties(families);
    let valid_bits = families
        .iter()
        .map(|family| family.timestamp_valid_bits)
        .max()
        .unwrap_or(0);
    state::update_physical_device_shared(physical_device, |data| {
        let changed = data.queue_families != translated;
        data.queue_families = translated;
        data.query_valid_bits = valid_bits;
        changed
    });
}

fn record_device_identity(
    physical_device: vk::PhysicalDevice,
    driver: &vk::PhysicalDeviceDriverProperties<'_>,
    identity: &vk::PhysicalDeviceIDProperties<'_>,
) {
    let driver_name = crate::translate::c_string(driver.driver_name.as_ptr());
    let driver_info = crate::translate::c_string(driver.driver_info.as_ptr());
    let device_uuid = identity.device_uuid;
    let driver_uuid = identity.driver_uuid;
    state::update_physical_device_shared(physical_device, |data| {
        let changed = data.driver_name != driver_name
            || data.driver_info != driver_info
            || data.device_uuid != device_uuid
            || data.driver_uuid != driver_uuid;
        data.driver_name = driver_name;
        data.driver_info = driver_info;
        data.device_uuid = device_uuid;
        data.driver_uuid = driver_uuid;
        changed
    });
}

pub unsafe extern "system" fn get_physical_device_properties(
    physical_device: vk::PhysicalDevice,
    properties: *mut vk::PhysicalDeviceProperties,
) {
    let Some(instance) = state::instance_for_physical_device(physical_device) else {
        return;
    };
    let Some(next) = state::instance_next(instance) else {
        return;
    };
    unsafe { (next.get_physical_device_properties)(physical_device, properties) };
    if properties.is_null() {
        return;
    }
    record_properties(physical_device, unsafe { &*properties });
}

pub unsafe extern "system" fn get_physical_device_properties2(
    physical_device: vk::PhysicalDevice,
    properties: *mut c_void,
) {
    let Some(instance) = state::instance_for_physical_device(physical_device) else {
        return;
    };
    let Some(next) = state::instance_next(instance) else {
        return;
    };
    match next.get_physical_device_properties2 {
        Some(call) => unsafe { call(physical_device, properties) },
        None => {
            if properties.is_null() {
                return;
            }
            let info = unsafe { &mut *properties.cast::<vk::PhysicalDeviceProperties2<'static>>() };
            unsafe { (next.get_physical_device_properties)(physical_device, &mut info.properties) };
        }
    }
    if properties.is_null() {
        return;
    }
    let info = unsafe { &*properties.cast::<vk::PhysicalDeviceProperties2<'static>>() };
    record_properties(physical_device, &info.properties);
    record_resolve_modes(physical_device, info.p_next);
    record_identity_chain(physical_device, info.p_next);
}

fn record_identity_chain(physical_device: vk::PhysicalDevice, chain: *mut c_void) {
    let driver = unsafe {
        crate::ffi::chain_find::<vk::PhysicalDeviceDriverProperties<'_>>(
            chain.cast(),
            vk::StructureType::PHYSICAL_DEVICE_DRIVER_PROPERTIES.as_raw(),
        )
        .map(|pointer| &*pointer)
    };
    let identity = unsafe {
        crate::ffi::chain_find::<vk::PhysicalDeviceIDProperties<'_>>(
            chain.cast(),
            vk::StructureType::PHYSICAL_DEVICE_ID_PROPERTIES.as_raw(),
        )
        .map(|pointer| &*pointer)
    };
    let (Some(driver), Some(identity)) = (driver, identity) else {
        return;
    };
    record_device_identity(physical_device, driver, identity);
}

fn probe_device_identity(physical_device: vk::PhysicalDevice, next: &crate::ffi::InstanceNext) {
    let Some(get_properties2) = next.get_physical_device_properties2 else {
        return;
    };
    let api_version = state::physical_device_data(physical_device)
        .map(|data| data.api_version)
        .unwrap_or(0);
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut identity = vk::PhysicalDeviceIDProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default();
    if api_version >= vk::API_VERSION_1_2 {
        driver.p_next = (&raw mut identity).cast();
        properties = properties.push_next(&mut driver);
    } else if api_version >= vk::API_VERSION_1_1 {
        properties = properties.push_next(&mut identity);
    } else {
        return;
    }
    unsafe { get_properties2(physical_device, (&raw mut properties).cast()) };
    record_device_identity(physical_device, &driver, &identity);
}

fn record_resolve_modes(physical_device: vk::PhysicalDevice, chain: *mut c_void) {
    let Some(pointer) = (unsafe {
        crate::ffi::chain_find::<vk::PhysicalDeviceDepthStencilResolveProperties>(
            chain.cast(),
            vk::StructureType::PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES.as_raw(),
        )
    }) else {
        return;
    };
    let properties = unsafe { &*pointer };
    let depth = properties.supported_depth_resolve_modes.as_raw();
    let stencil = properties.supported_stencil_resolve_modes.as_raw();
    state::update_physical_device_shared(physical_device, |data| {
        let changed = data.depth_resolve_modes != depth
            || data.stencil_resolve_modes != stencil
            || !data.resolve_modes_known;
        data.depth_resolve_modes = depth;
        data.stencil_resolve_modes = stencil;
        data.resolve_modes_known = true;
        changed
    });
}

fn probe_resolve_modes(physical_device: vk::PhysicalDevice, next: &crate::ffi::InstanceNext) {
    let Some(get_properties2) = next.get_physical_device_properties2 else {
        return;
    };
    let mut resolve = vk::PhysicalDeviceDepthStencilResolveProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut resolve);
    unsafe { get_properties2(physical_device, (&raw mut properties).cast()) };
    let depth = resolve.supported_depth_resolve_modes.as_raw();
    let stencil = resolve.supported_stencil_resolve_modes.as_raw();
    state::update_physical_device_shared(physical_device, |data| {
        let changed = data.depth_resolve_modes != depth
            || data.stencil_resolve_modes != stencil
            || !data.resolve_modes_known;
        data.depth_resolve_modes = depth;
        data.stencil_resolve_modes = stencil;
        data.resolve_modes_known = true;
        changed
    });
}

pub unsafe extern "system" fn get_physical_device_memory_properties(
    physical_device: vk::PhysicalDevice,
    properties: *mut vk::PhysicalDeviceMemoryProperties,
) {
    let Some(instance) = state::instance_for_physical_device(physical_device) else {
        return;
    };
    let Some(next) = state::instance_next(instance) else {
        return;
    };
    unsafe { (next.get_physical_device_memory_properties)(physical_device, properties) };
    if properties.is_null() {
        return;
    }
    record_memory_properties(physical_device, unsafe { &*properties });
}

pub unsafe extern "system" fn get_physical_device_memory_properties2(
    physical_device: vk::PhysicalDevice,
    properties: *mut c_void,
) {
    let Some(instance) = state::instance_for_physical_device(physical_device) else {
        return;
    };
    let Some(next) = state::instance_next(instance) else {
        return;
    };
    match next.get_physical_device_memory_properties2 {
        Some(call) => unsafe { call(physical_device, properties) },
        None => {
            if properties.is_null() {
                return;
            }
            let info =
                unsafe { &mut *properties.cast::<vk::PhysicalDeviceMemoryProperties2<'static>>() };
            unsafe {
                (next.get_physical_device_memory_properties)(
                    physical_device,
                    &mut info.memory_properties,
                )
            };
        }
    }
    if properties.is_null() {
        return;
    }
    let info = unsafe { &*properties.cast::<vk::PhysicalDeviceMemoryProperties2<'static>>() };
    record_memory_properties(physical_device, &info.memory_properties);
}

pub unsafe extern "system" fn get_physical_device_queue_family_properties(
    physical_device: vk::PhysicalDevice,
    count: *mut u32,
    properties: *mut vk::QueueFamilyProperties,
) {
    let Some(instance) = state::instance_for_physical_device(physical_device) else {
        return;
    };
    let Some(next) = state::instance_next(instance) else {
        return;
    };
    unsafe {
        (next.get_physical_device_queue_family_properties)(physical_device, count, properties)
    };
    if properties.is_null() || count.is_null() {
        return;
    }
    record_queue_families(physical_device, unsafe {
        std::slice::from_raw_parts(properties, *count as usize)
    });
}

pub unsafe extern "system" fn get_physical_device_queue_family_properties2(
    physical_device: vk::PhysicalDevice,
    count: *mut u32,
    properties: *mut c_void,
) {
    let Some(instance) = state::instance_for_physical_device(physical_device) else {
        return;
    };
    let Some(next) = state::instance_next(instance) else {
        return;
    };
    let families: Vec<vk::QueueFamilyProperties> = match next
        .get_physical_device_queue_family_properties2
    {
        Some(call) => {
            unsafe { call(physical_device, count, properties) };
            if properties.is_null() || count.is_null() {
                return;
            }
            let entries = unsafe {
                std::slice::from_raw_parts(
                    properties.cast::<vk::QueueFamilyProperties2<'static>>(),
                    *count as usize,
                )
            };
            entries
                .iter()
                .map(|entry| entry.queue_family_properties)
                .collect()
        }
        None => {
            if count.is_null() {
                return;
            }
            if properties.is_null() {
                unsafe {
                    (next.get_physical_device_queue_family_properties)(
                        physical_device,
                        count,
                        std::ptr::null_mut(),
                    )
                };
                return;
            }
            let mut plain = vec![vk::QueueFamilyProperties::default(); unsafe { *count } as usize];
            unsafe {
                (next.get_physical_device_queue_family_properties)(
                    physical_device,
                    count,
                    plain.as_mut_ptr(),
                )
            };
            plain.truncate(unsafe { *count } as usize);
            let entries = unsafe {
                std::slice::from_raw_parts_mut(
                    properties.cast::<vk::QueueFamilyProperties2<'static>>(),
                    plain.len(),
                )
            };
            for (entry, family) in entries.iter_mut().zip(plain.iter().copied()) {
                entry.queue_family_properties = family;
            }
            plain
        }
    };
    if families.is_empty() {
        return;
    }
    record_queue_families(physical_device, &families);
}

pub unsafe extern "system" fn create_device(
    physical_device: vk::PhysicalDevice,
    create_info: *const vk::DeviceCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    device: *mut vk::Device,
) -> vk::Result {
    if create_info.is_null() || device.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let next_pointer = unsafe { (*create_info).p_next };
    let Some(link) = (unsafe { find_device_link(next_pointer) }) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let link = unsafe { &*link };
    let Some(next_get_instance_proc_addr) = link.next_get_instance_proc_addr else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_get_device_proc_addr) = link.next_get_device_proc_addr else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let next_create: unsafe extern "system" fn(
        vk::PhysicalDevice,
        *const vk::DeviceCreateInfo<'_>,
        *const vk::AllocationCallbacks<'_>,
        *mut vk::Device,
    ) -> vk::Result = unsafe {
        instance_function(
            next_get_instance_proc_addr,
            vk::Instance::null(),
            c"vkCreateDevice",
        )
    };
    let instance =
        state::instance_for_physical_device_shared(physical_device).and_then(state::instance_next);
    let Some(instance) = instance else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(instance_api_version) = state::instance_for_physical_device_shared(physical_device)
        .and_then(state::instance_api_version_shared)
    else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    state::register_physical_devices_shared(instance.instance, std::iter::once(physical_device));
    let device_api_version = state::physical_device_data(physical_device)
        .map(|data| data.api_version.min(instance_api_version))
        .unwrap_or(instance_api_version);
    let original_info = create_info;
    let chain_state = unsafe { crate::translate::timeline_features_in_chain(&*original_info) };
    let timeline_extension = unsafe {
        crate::translate::device_extension_supported(
            instance.get_instance_proc_addr,
            instance.instance,
            physical_device,
            c"VK_KHR_timeline_semaphore",
        )
    };
    let timeline_core_probe = if device_api_version >= vk::API_VERSION_1_2 {
        instance
            .get_physical_device_features2
            .is_some_and(|features2| {
                crate::translate::timeline_semaphore_supported(physical_device, features2)
            })
    } else {
        false
    };
    let timeline_probe = timeline_extension || timeline_core_probe;
    let timeline_capable = match chain_state {
        Some(enabled) => enabled,
        None => timeline_probe,
    };
    let inject_timeline = timeline_capable && chain_state.is_none();
    let mut extra_extensions: Vec<&'static CStr> = Vec::new();
    if state::tables().capturing()
        && unsafe {
            crate::translate::device_extension_supported(
                instance.get_instance_proc_addr,
                instance.instance,
                physical_device,
                c"VK_KHR_calibrated_timestamps",
            )
        }
    {
        extra_extensions.push(c"VK_KHR_calibrated_timestamps");
    }
    if inject_timeline && device_api_version < vk::API_VERSION_1_2 {
        extra_extensions.push(c"VK_KHR_timeline_semaphore");
    }
    let patch = unsafe {
        crate::translate::patched_device_create(&*original_info, &extra_extensions, inject_timeline)
    };
    let create_info = match &patch {
        Some(patched) => patched.as_info(),
        None => create_info,
    };
    let physical_device_index = state::physical_device_index_shared(physical_device);
    let set_device_loader_data =
        unsafe { crate::ffi::find_device_loader_data_callback(next_pointer) };
    let extensions = crate::translate::device_extensions(unsafe { &*original_info });
    let features_chain = crate::feature::FeatureChain::read(unsafe { &*original_info });
    {
        let mut properties = vk::PhysicalDeviceProperties::default();
        unsafe { (instance.get_physical_device_properties)(physical_device, &mut properties) };
        record_properties(physical_device, &properties);
    }
    {
        let mut family_count = 0u32;
        unsafe {
            (instance.get_physical_device_queue_family_properties)(
                physical_device,
                &mut family_count,
                std::ptr::null_mut(),
            )
        };
        if family_count > 0 {
            let mut families = vec![vk::QueueFamilyProperties::default(); family_count as usize];
            unsafe {
                (instance.get_physical_device_queue_family_properties)(
                    physical_device,
                    &mut family_count,
                    families.as_mut_ptr(),
                )
            };
            families.truncate(family_count as usize);
            record_queue_families(physical_device, &families);
        }
    }
    {
        let mut memory = vk::PhysicalDeviceMemoryProperties::default();
        unsafe { (instance.get_physical_device_memory_properties)(physical_device, &mut memory) };
        record_memory_properties(physical_device, &memory);
    }
    probe_device_identity(physical_device, &instance);
    let needs_resolve_modes = {
        state::physical_device_data(physical_device)
            .is_none_or(|data| !data.resolve_modes_known && data.api_version >= vk::API_VERSION_1_2)
    };
    if needs_resolve_modes {
        probe_resolve_modes(physical_device, &instance);
    }
    let families = crate::translate::device_queues(
        unsafe { &*create_info },
        state::physical_device_data(physical_device).as_ref(),
    );
    let mut features = crate::translate::device_features(unsafe { &*original_info });
    if let Some(data) = state::physical_device_data(physical_device) {
        features.depth_resolve_modes = data.depth_resolve_modes;
        features.stencil_resolve_modes = data.stencil_resolve_modes;
    }
    unsafe { advance_device_link(next_pointer) };
    let mut result = unsafe { next_create(physical_device, create_info, allocator, device) };
    let mut injected_failed = false;
    if result != vk::Result::SUCCESS && inject_timeline {
        result = unsafe { next_create(physical_device, original_info, allocator, device) };
        injected_failed = true;
    }
    if result != vk::Result::SUCCESS {
        return result;
    }
    let timeline_capable = timeline_capable && !injected_failed;
    let created = unsafe { *device };
    let next = unsafe { crate::ffi::DeviceNext::load(next_get_device_proc_addr, created) };
    let next = std::sync::Arc::new(next);
    let ash = std::sync::Arc::new(unsafe {
        ash::Device::load_with(
            |name| {
                let pointer = (next.get_device_proc_addr)(created, name.as_ptr());
                pointer.map_or(std::ptr::null(), |function| {
                    function as *const std::ffi::c_void
                })
            },
            created,
        )
    });
    state::register_device_shared(
        created,
        DeviceData {
            next: std::sync::Arc::clone(&next),
            instance,
            physical_device,
            set_device_loader_data,
            features,
            ash,
            sync: std::sync::Arc::new(crate::timelines::DeviceSync::new(timeline_capable)),
            index: u32::MAX,
        },
        DeviceInfo {
            physical_device: physical_device_index,
            api_version: device_api_version,
            flags: unsafe { (*original_info).flags.as_raw() },
            enabled_extensions: extensions,
            enabled_features: features_chain.blocks,
            unknown_features: features_chain.unknown,
            queue_families: families,
        },
    );
    state::attach_device(created, std::sync::Arc::clone(&next));
    register_device_queues(created, unsafe { &*original_info }, next);
    result
}

fn register_device_queues(
    device: vk::Device,
    info: &vk::DeviceCreateInfo<'_>,
    next: std::sync::Arc<crate::ffi::DeviceNext>,
) {
    if info.p_queue_create_infos.is_null() || info.queue_create_info_count == 0 {
        return;
    }
    let physical = state::physical_device_of_shared(device);
    let queue_count_of = |family: u32| -> u32 {
        physical
            .and_then(state::physical_device_data)
            .and_then(|data| {
                data.queue_families
                    .iter()
                    .find(|entry| entry.index == family)
                    .map(|entry| entry.queue_count)
            })
            .unwrap_or(0)
    };
    let creates = unsafe {
        std::slice::from_raw_parts(
            info.p_queue_create_infos,
            info.queue_create_info_count as usize,
        )
    };
    let device_handle = device.as_raw() as usize;
    for create in creates {
        let available = queue_count_of(create.queue_family_index);
        for index in 0..create.queue_count.min(available) {
            let mut queue = vk::Queue::null();
            unsafe {
                (next.get_device_queue)(device, create.queue_family_index, index, &mut queue)
            };
            if queue.is_null() {
                continue;
            }
            state::register_queue_shared(
                queue,
                create.queue_family_index,
                index,
                std::sync::Arc::clone(&next),
                device_handle,
            );
        }
    }
}

pub unsafe extern "system" fn destroy_device(
    device: vk::Device,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    let queue = {
        let layer = state::layer();
        layer
            .queue_for_device(device.as_raw() as usize, None)
            .map(|entry| entry.0)
    };
    let flushed = {
        let _order = crate::order::submission_order();
        let job = state::layer().prepare_flush(queue);
        match job {
            Some(job) => {
                crate::queue::ordered_stage(Some(job));
                true
            }
            None => false,
        }
    };
    if flushed {
        state::complete_capture();
    }
    crate::finalize::join();
    unsafe { (next.destroy_device)(device, allocator) };
    state::detach_device(device);
    state::unregister_device_shared(device);
}

#[unsafe(export_name = "vkEnumerateInstanceExtensionProperties")]
unsafe extern "system" fn enumerate_instance_extension_properties(
    layer_name: *const c_char,
    count: *mut u32,
    properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    let _ = properties;
    if layer_name.is_null() {
        return vk::Result::ERROR_LAYER_NOT_PRESENT;
    }
    let name = unsafe { CStr::from_ptr(layer_name) };
    if name.to_bytes() == crate::host::LAYER_NAME.as_bytes() {
        if !count.is_null() {
            unsafe { *count = 0 };
        }
        return vk::Result::SUCCESS;
    }
    vk::Result::ERROR_LAYER_NOT_PRESENT
}
