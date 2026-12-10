use lampas_core::binary::{Reader, Writer};

use crate::codec::{get_strings, put_strings};
use crate::error::Result;

#[derive(Clone, Debug)]
pub struct CaptureInfo {
    pub tool_version: String,
    pub api_version: u32,
    pub app_name: String,
    pub app_version: u32,
    pub engine_name: String,
    pub engine_version: u32,
    pub started_unix_seconds: u64,
    pub process_id: u32,
    pub executable: String,
}

impl CaptureInfo {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.string(&self.tool_version)?;
        writer.u32(self.api_version);
        writer.string(&self.app_name)?;
        writer.u32(self.app_version);
        writer.string(&self.engine_name)?;
        writer.u32(self.engine_version);
        writer.u64(self.started_unix_seconds);
        writer.u32(self.process_id);
        writer.string(&self.executable)?;
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            tool_version: reader.string()?,
            api_version: reader.u32()?,
            app_name: reader.string()?,
            app_version: reader.u32()?,
            engine_name: reader.string()?,
            engine_version: reader.u32()?,
            started_unix_seconds: reader.u64()?,
            process_id: reader.u32()?,
            executable: reader.string()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct InstanceInfo {
    pub api_version: u32,
    pub enabled_layers: Vec<String>,
    pub enabled_extensions: Vec<String>,
}

impl InstanceInfo {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.api_version);
        put_strings(writer, &self.enabled_layers)?;
        put_strings(writer, &self.enabled_extensions)
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            api_version: reader.u32()?,
            enabled_layers: get_strings(reader)?,
            enabled_extensions: get_strings(reader)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryHeap {
    pub size: u64,
    pub device_local: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryType {
    pub flags: u32,
    pub heap: u32,
}

#[derive(Clone, Debug)]
pub struct PhysicalDeviceInfo {
    pub index: u32,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub device_type: u32,
    pub api_version: u32,
    pub driver_name: String,
    pub driver_info: String,
    pub memory_heaps: Vec<MemoryHeap>,
    pub memory_types: Vec<MemoryType>,
    pub queue_families: Vec<QueueFamilyInfo>,
    pub noncoherent_atom: u64,
    pub timestamp_period: f32,
    pub device_uuid: [u8; 16],
    pub driver_uuid: [u8; 16],
}

impl PhysicalDeviceInfo {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.index);
        writer.string(&self.name)?;
        writer.u32(self.vendor_id);
        writer.u32(self.device_id);
        writer.u32(self.driver_version);
        writer.u32(self.device_type);
        writer.u32(self.api_version);
        writer.string(&self.driver_name)?;
        writer.string(&self.driver_info)?;
        writer.count(self.memory_heaps.len())?;
        for heap in &self.memory_heaps {
            writer.u64(heap.size);
            writer.bool(heap.device_local);
        }
        writer.count(self.memory_types.len())?;
        for memory_type in &self.memory_types {
            writer.u32(memory_type.flags);
            writer.u32(memory_type.heap);
        }
        writer.count(self.queue_families.len())?;
        for family in &self.queue_families {
            family.encode(writer);
        }
        writer.u64(self.noncoherent_atom);
        writer.f32(self.timestamp_period);
        writer.bytes(&self.device_uuid);
        writer.bytes(&self.driver_uuid);
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let index = reader.u32()?;
        let name = reader.string()?;
        let vendor_id = reader.u32()?;
        let device_id = reader.u32()?;
        let driver_version = reader.u32()?;
        let device_type = reader.u32()?;
        let api_version = reader.u32()?;
        let driver_name = reader.string()?;
        let driver_info = reader.string()?;
        let heap_count = reader.count()?;
        let mut memory_heaps = Vec::with_capacity(heap_count.min(64));
        for _ in 0..heap_count {
            memory_heaps.push(MemoryHeap {
                size: reader.u64()?,
                device_local: reader.bool()?,
            });
        }
        let type_count = reader.count()?;
        let mut memory_types = Vec::with_capacity(type_count.min(64));
        for _ in 0..type_count {
            memory_types.push(MemoryType {
                flags: reader.u32()?,
                heap: reader.u32()?,
            });
        }
        let family_count = reader.count()?;
        let mut queue_families = Vec::with_capacity(family_count.min(64));
        for _ in 0..family_count {
            queue_families.push(QueueFamilyInfo::decode(reader)?);
        }
        let noncoherent_atom = reader.u64()?;
        let timestamp_period = reader.f32()?;
        let device_uuid: [u8; 16] = reader
            .slice(16)?
            .try_into()
            .expect("lampas device uuid is 16 bytes");
        let driver_uuid: [u8; 16] = reader
            .slice(16)?
            .try_into()
            .expect("lampas driver uuid is 16 bytes");
        Ok(Self {
            index,
            name,
            vendor_id,
            device_id,
            driver_version,
            device_type,
            api_version,
            driver_name,
            driver_info,
            memory_heaps,
            memory_types,
            queue_families,
            noncoherent_atom,
            timestamp_period,
            device_uuid,
            driver_uuid,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueFamilyInfo {
    pub index: u32,
    pub queue_count: u32,
    pub flags: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: [u32; 3],
}

impl QueueFamilyInfo {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u32(self.index);
        writer.u32(self.queue_count);
        writer.u32(self.flags);
        writer.u32(self.timestamp_valid_bits);
        for dimension in self.min_image_transfer_granularity {
            writer.u32(dimension);
        }
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            index: reader.u32()?,
            queue_count: reader.u32()?,
            flags: reader.u32()?,
            timestamp_valid_bits: reader.u32()?,
            min_image_transfer_granularity: [reader.u32()?, reader.u32()?, reader.u32()?],
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeatureBlock {
    pub structure_type: u32,
    pub name: String,
    pub values: Vec<u32>,
}

impl FeatureBlock {
    pub fn of(structure_type: u32, name: impl Into<String>, values: Vec<u32>) -> Self {
        Self {
            structure_type,
            name: name.into(),
            values,
        }
    }

    pub fn enabled(&self) -> impl Iterator<Item = usize> + '_ {
        self.values
            .iter()
            .enumerate()
            .filter(|(_, value)| **value != 0)
            .map(|(index, _)| index)
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.structure_type);
        writer.string(&self.name)?;
        writer.count(self.values.len())?;
        for value in &self.values {
            writer.u32(*value);
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let structure_type = reader.u32()?;
        let name = reader.string()?;
        let count = reader.count()?;
        let mut values = Vec::with_capacity(count.min(1 << 12));
        for _ in 0..count {
            values.push(reader.u32()?);
        }
        Ok(Self {
            structure_type,
            name,
            values,
        })
    }

    pub fn differences(&self, supported: &Self) -> Vec<usize> {
        self.enabled()
            .filter(|index| supported.values.get(*index).copied().unwrap_or(0) == 0)
            .collect()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct QueueInfo {
    pub id: u32,
    pub device: u32,
    pub family: u32,
    pub index: u32,
}

impl QueueInfo {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.id);
        writer.u32(self.device);
        writer.u32(self.family);
        writer.u32(self.index);
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            id: reader.u32()?,
            device: reader.u32()?,
            family: reader.u32()?,
            index: reader.u32()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct DeviceQueue {
    pub index: u32,
    pub flags: u32,
    pub priorities: Vec<f32>,
}

impl DeviceQueue {
    pub fn queue_count(&self) -> u32 {
        u32::try_from(self.priorities.len()).expect("lampas device queue count fits the model")
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.index);
        writer.u32(self.flags);
        writer.count(self.priorities.len())?;
        for priority in &self.priorities {
            writer.u32(priority.to_bits());
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let index = reader.u32()?;
        let flags = reader.u32()?;
        let count = reader.count()?;
        let mut priorities = Vec::with_capacity(count.min(1 << 8));
        for _ in 0..count {
            priorities.push(f32::from_bits(reader.u32()?));
        }
        Ok(Self {
            index,
            flags,
            priorities,
        })
    }
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub physical_device: u32,
    pub api_version: u32,
    pub flags: u32,
    pub enabled_extensions: Vec<String>,
    pub enabled_features: Vec<FeatureBlock>,
    pub unknown_features: Vec<u32>,
    pub queue_families: Vec<DeviceQueue>,
}

impl DeviceInfo {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.physical_device);
        writer.u32(self.api_version);
        writer.u32(self.flags);
        put_strings(writer, &self.enabled_extensions)?;
        writer.count(self.enabled_features.len())?;
        for feature in &self.enabled_features {
            feature.encode(writer)?;
        }
        writer.count(self.unknown_features.len())?;
        for structure_type in &self.unknown_features {
            writer.u32(*structure_type);
        }
        writer.count(self.queue_families.len())?;
        for family in &self.queue_families {
            family.encode(writer)?;
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let physical_device = reader.u32()?;
        let api_version = reader.u32()?;
        let flags = reader.u32()?;
        let enabled_extensions = get_strings(reader)?;
        let feature_count = reader.count()?;
        let mut enabled_features = Vec::with_capacity(feature_count.min(1 << 8));
        for _ in 0..feature_count {
            enabled_features.push(FeatureBlock::decode(reader)?);
        }
        let unknown_count = reader.count()?;
        let mut unknown_features = Vec::with_capacity(unknown_count.min(1 << 8));
        for _ in 0..unknown_count {
            unknown_features.push(reader.u32()?);
        }
        let family_count = reader.count()?;
        let mut queue_families = Vec::with_capacity(family_count.min(64));
        for _ in 0..family_count {
            queue_families.push(DeviceQueue::decode(reader)?);
        }
        Ok(Self {
            physical_device,
            api_version,
            flags,
            enabled_extensions,
            enabled_features,
            unknown_features,
            queue_families,
        })
    }

    pub fn feature(&self, structure_type: u32) -> Option<&FeatureBlock> {
        self.enabled_features
            .iter()
            .find(|block| block.structure_type == structure_type)
    }
}
