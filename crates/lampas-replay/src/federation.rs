use std::ffi::CStr;

use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::Capture;

use crate::device::DevicePlan;
use crate::error::Error;
use crate::realm::Realm;

pub struct Federation {
    entry: ash::Entry,
    instance: ash::Instance,
    pub realms: Vec<Realm>,
    pub validation: Option<Validation>,
    pub warnings: Vec<String>,
    api_version: u32,
}

pub struct Validation {
    loader: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
    messages: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

impl Validation {
    pub fn messages(&self) -> Vec<String> {
        match self.messages.lock() {
            Ok(messages) => messages.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }
}

unsafe extern "system" fn validation_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    kinds: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    if data.is_null() || user.is_null() {
        return vk::FALSE;
    }
    let data = unsafe { &*data };
    let messages = unsafe { &*user.cast::<std::sync::Mutex<Vec<String>>>() };
    let text = if data.p_message.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(data.p_message) }
            .to_string_lossy()
            .into_owned()
    };
    let severity = if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        "error"
    } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        "warning"
    } else {
        "info"
    };
    let mut labels = Vec::new();
    for (flag, label) in [
        (vk::DebugUtilsMessageTypeFlagsEXT::GENERAL, "general"),
        (vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION, "validation"),
        (
            vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            "performance",
        ),
        (
            vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING,
            "device_address_binding",
        ),
    ] {
        if kinds.contains(flag) {
            labels.push(label);
        }
    }
    let entry = format!(
        "{severity}[{}] {text}",
        if labels.is_empty() {
            "-".to_owned()
        } else {
            labels.join("|")
        }
    );
    if let Ok(mut messages) = messages.lock() {
        messages.push(entry);
    }
    vk::FALSE
}

impl Federation {
    pub fn create(capture: &Capture, validate: bool) -> Result<Self, Error> {
        Self::create_with(capture, validate, false)
    }

    pub fn create_with(
        capture: &Capture,
        validate: bool,
        buffer_device_address: bool,
    ) -> Result<Self, Error> {
        if capture.devices.is_empty() {
            return Err(Error::NoDevice);
        }
        let plans: Vec<DevicePlan> = (0..capture.devices.len())
            .map(|index| DevicePlan::of(capture, index))
            .collect::<Result<_, Error>>()?;
        Self::create_planned(&plans, validate, buffer_device_address)
    }

    pub fn create_planned(
        plans: &[DevicePlan],
        validate: bool,
        buffer_device_address: bool,
    ) -> Result<Self, Error> {
        if plans.is_empty() {
            return Err(Error::NoDevice);
        }
        let shared = plans[0].profile.clone();
        let entry =
            unsafe { ash::Entry::load() }.map_err(|error| Error::Loader(error.to_string()))?;
        trace("entry loaded");
        let instance_extensions = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(|source| Error::Vulkan {
                call: "vkEnumerateInstanceExtensionProperties",
                source,
            })?;
        let available_instance_extensions: Vec<String> = instance_extensions
            .iter()
            .map(|extension| {
                unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        let mut instance_extension_names =
            shared.instance_extensions(&available_instance_extensions)?;
        let debug_utils = available_instance_extensions
            .iter()
            .any(|extension| extension == "VK_EXT_debug_utils");
        if validate && !debug_utils {
            return Err(Error::MissingDebugUtils);
        }
        if validate
            && !instance_extension_names
                .iter()
                .any(|extension| extension == "VK_EXT_debug_utils")
        {
            instance_extension_names.push("VK_EXT_debug_utils".to_owned());
        }
        let instance_extension_strings: Vec<std::ffi::CString> = instance_extension_names
            .iter()
            .map(|name| crate::context::c_string(name))
            .collect::<Result<_, Error>>()?;
        let instance_extension_pointers: Vec<*const std::ffi::c_char> = instance_extension_strings
            .iter()
            .map(|name| name.as_ptr())
            .collect();
        let layer_names: Vec<*const std::ffi::c_char> = if validate {
            let available = unsafe { entry.enumerate_instance_layer_properties() }
                .map_err(|source| Error::Vulkan {
                    call: "vkEnumerateInstanceLayerProperties",
                    source,
                })?
                .iter()
                .any(|layer| {
                    unsafe { CStr::from_ptr(layer.layer_name.as_ptr()) }.to_bytes()
                        == b"VK_LAYER_KHRONOS_validation"
                });
            if !available {
                return Err(Error::MissingValidationLayer);
            }
            vec![c"VK_LAYER_KHRONOS_validation".as_ptr()]
        } else {
            Vec::new()
        };
        let supported_api = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|source| Error::Vulkan {
                call: "vkEnumerateInstanceVersion",
                source,
            })?
            .unwrap_or(vk::API_VERSION_1_0);
        let application = vk::ApplicationInfo::default()
            .application_name(c"lampas replay")
            .application_version(1)
            .engine_name(c"lampas")
            .engine_version(1)
            .api_version(shared.instance_api_version().max(supported_api));
        let mut instance_info = vk::InstanceCreateInfo::default()
            .application_info(&application)
            .enabled_extension_names(&instance_extension_pointers)
            .enabled_layer_names(&layer_names);
        if instance_extension_names
            .iter()
            .any(|extension| extension == "VK_KHR_portability_enumeration")
        {
            instance_info = instance_info.flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }
        let instance =
            unsafe { entry.create_instance(&instance_info, None) }.map_err(|source| {
                Error::Vulkan {
                    call: "vkCreateInstance",
                    source,
                }
            })?;
        trace("instance created");
        let validation = if validate {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let messages = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(validation_message))
                .user_data(std::sync::Arc::as_ptr(&messages).cast_mut().cast());
            let messenger =
                unsafe { loader.create_debug_utils_messenger(&info, None) }.map_err(|source| {
                    unsafe { instance.destroy_instance(None) };
                    Error::Vulkan {
                        call: "vkCreateDebugUtilsMessengerEXT",
                        source,
                    }
                })?;
            Some(Validation {
                loader,
                messenger,
                messages,
            })
        } else {
            None
        };
        let mut warnings: Vec<String> = Vec::new();
        let mut realms = Vec::with_capacity(plans.len());
        let mut first_error: Option<Error> = None;
        let results: Vec<Result<(Vec<String>, Realm), Error>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(plans.len());
            for plan in plans {
                handles.push(scope.spawn(|| {
                    let mut local_warnings = Vec::new();
                    let result = Realm::create_planned(
                        &entry,
                        &instance,
                        plan,
                        buffer_device_address,
                        &mut local_warnings,
                    );
                    result.map(|realm| (local_warnings, realm))
                }));
            }
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .expect("lampas realm creation thread must not panic")
                })
                .collect()
        });
        for result in results {
            match result {
                Ok((mut local_warnings, realm)) => {
                    warnings.append(&mut local_warnings);
                    realms.push(realm);
                }
                Err(error) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
            }
        }
        if let Some(error) = first_error {
            drop(realms);
            if let Some(validation) = validation.as_ref() {
                unsafe {
                    validation
                        .loader
                        .destroy_debug_utils_messenger(validation.messenger, None);
                    instance.destroy_instance(None);
                }
            } else {
                unsafe { instance.destroy_instance(None) };
            }
            return Err(error);
        }
        Ok(Self {
            entry,
            instance,
            realms,
            validation,
            warnings,
            api_version: shared.instance_api_version().max(supported_api),
        })
    }

    pub fn instance(&self) -> &ash::Instance {
        &self.instance
    }

    pub fn device_api(&self) -> u32 {
        self.api_version
    }

    pub fn realm(&self, index: usize) -> &Realm {
        &self.realms[index]
    }

    pub fn realm_of(&self, capture: &Capture, id: ObjectId) -> Result<usize, Error> {
        let entry = capture
            .objects
            .get(id)
            .ok_or(Error::MissingObject(id.raw()))?;
        validated_owner(id, entry.device, self.realms.len())
    }

    pub fn object_realm<'a>(&'a self, capture: &Capture, id: ObjectId) -> Result<&'a Realm, Error> {
        Ok(self.realm(self.realm_of(capture, id)?))
    }

    pub fn queue_device(&self, capture: &Capture, queue: u32) -> Result<usize, Error> {
        let device = capture
            .queues
            .get(&queue)
            .map(|info| info.device)
            .ok_or(Error::MissingQueue(queue))?;
        let index = device as usize;
        if index >= self.realms.len() {
            return Err(Error::QueueDeviceOutOfRange {
                queue,
                device,
                realms: self.realms.len(),
            });
        }
        Ok(index)
    }

    pub fn queue_realm<'a>(&'a self, capture: &Capture, queue: u32) -> Result<&'a Realm, Error> {
        Ok(self.realm(self.queue_device(capture, queue)?))
    }

    pub fn wait_idle(&self) -> Result<(), Error> {
        for realm in &self.realms {
            realm.wait_idle()?;
        }
        Ok(())
    }

    pub fn name(&self) -> String {
        match self.realms.len() {
            1 => self.realms[0].name.clone(),
            _ => self
                .realms
                .iter()
                .map(|realm| realm.name.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        }
    }
}

impl Drop for Federation {
    fn drop(&mut self) {
        drop(std::mem::take(&mut self.realms));
        unsafe {
            if let Some(validation) = self.validation.take() {
                validation
                    .loader
                    .destroy_debug_utils_messenger(validation.messenger, None);
            }
            self.instance.destroy_instance(None);
        }
        let _ = &self.entry;
    }
}

pub fn validated_owner(id: ObjectId, device: Option<u32>, realms: usize) -> Result<usize, Error> {
    let device = device.ok_or(Error::UnattributedObject(id))?;
    let index = device as usize;
    if index >= realms {
        return Err(Error::DeviceOutOfRange {
            object: id,
            device,
            realms,
        });
    }
    Ok(index)
}

fn trace(message: &str) {
    crate::context::trace(message);
}

#[cfg(test)]
mod tests {
    use lampas_core::{GraphicsApi, ObjectId};
    use lampas_frame::Capture;
    use lampas_model::vulkan::{AccelerationStructure, Object};

    use super::validated_owner;
    use crate::error::Error;

    fn structure() -> ObjectId {
        ObjectId::from_raw(41)
    }

    fn capture_with(device: Option<u32>) -> Capture {
        let mut capture = Capture::blank(GraphicsApi::Vulkan);
        capture.objects.insert(
            structure(),
            device,
            "structure".to_owned(),
            Object::AccelerationStructure(AccelerationStructure::default()),
        );
        capture
    }

    #[test]
    fn validated_owner_accepts_attributed_in_range_device() {
        assert_eq!(validated_owner(structure(), Some(1), 2).unwrap(), 1);
    }

    #[test]
    fn validated_owner_rejects_missing_attribution() {
        assert!(matches!(
            validated_owner(structure(), None, 2),
            Err(Error::UnattributedObject(_))
        ));
    }

    #[test]
    fn validated_owner_rejects_out_of_range_device() {
        assert!(matches!(
            validated_owner(structure(), Some(2), 2),
            Err(Error::DeviceOutOfRange { .. })
        ));
    }

    #[test]
    fn realm_of_reads_the_captured_attribution() {
        let capture = capture_with(Some(0));
        let owner = validated_owner(
            structure(),
            capture
                .objects
                .get(structure())
                .and_then(|entry| entry.device),
            1,
        );
        assert_eq!(owner.unwrap(), 0);
        let capture = capture_with(None);
        let owner = validated_owner(
            structure(),
            capture
                .objects
                .get(structure())
                .and_then(|entry| entry.device),
            1,
        );
        assert!(matches!(owner, Err(Error::UnattributedObject(_))));
    }
}
