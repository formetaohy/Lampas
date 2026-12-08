use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};

use crate::codec::get_vec;
use crate::error::Result;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SparseImageAspect {
    pub aspect: u32,
    pub granularity: [u32; 3],
    pub flags: u32,
    pub mip_tail_first_lod: u32,
    pub mip_tail_size: u64,
    pub mip_tail_offset: u64,
    pub mip_tail_stride: u64,
}

impl SparseImageAspect {
    pub fn blocks(self, extent: [u32; 3]) -> u64 {
        let mut blocks = 1u64;
        for axis in 0..3 {
            blocks = blocks.saturating_mul(u64::from(
                extent[axis].div_ceil(self.granularity[axis].max(1)),
            ));
        }
        blocks
    }

    pub fn span(self, block_bytes: u64, extent: [u32; 3]) -> u64 {
        self.blocks(extent).saturating_mul(block_bytes)
    }

    pub fn carries_mip(self, mip_level: u32) -> bool {
        mip_level < self.mip_tail_first_lod
    }

    pub fn encode(self, writer: &mut Writer) {
        writer.u32(self.aspect);
        for value in self.granularity {
            writer.u32(value);
        }
        writer.u32(self.flags);
        writer.u32(self.mip_tail_first_lod);
        writer.u64(self.mip_tail_size);
        writer.u64(self.mip_tail_offset);
        writer.u64(self.mip_tail_stride);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            aspect: reader.u32()?,
            granularity: [reader.u32()?, reader.u32()?, reader.u32()?],
            flags: reader.u32()?,
            mip_tail_first_lod: reader.u32()?,
            mip_tail_size: reader.u64()?,
            mip_tail_offset: reader.u64()?,
            mip_tail_stride: reader.u64()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct SparseImageMemory {
    pub image: ObjectId,
    pub block_bytes: u64,
    pub aspects: Vec<SparseImageAspect>,
}

impl SparseImageMemory {
    pub fn aspect(&self, mask: u32) -> Option<SparseImageAspect> {
        self.aspects
            .iter()
            .copied()
            .find(|aspect| aspect.aspect == mask)
    }

    pub fn matching(&self, mask: u32) -> Vec<SparseImageAspect> {
        self.aspects
            .iter()
            .copied()
            .filter(|aspect| aspect.aspect & !mask == 0)
            .collect()
    }

    pub fn span(&self, mask: u32, extent: [u32; 3]) -> Option<u64> {
        let matching = self.matching(mask);
        if matching.is_empty() {
            return None;
        }
        Some(matching.iter().fold(0u64, |total, aspect| {
            total.saturating_add(aspect.span(self.block_bytes, extent))
        }))
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.image.raw());
        writer.u64(self.block_bytes);
        writer.count(self.aspects.len())?;
        for aspect in &self.aspects {
            aspect.encode(writer);
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            image: ObjectId::from_raw(reader.u32()?),
            block_bytes: reader.u64()?,
            aspects: get_vec(reader, SparseImageAspect::decode)?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SparseBufferMemory {
    pub buffer: ObjectId,
    pub block_bytes: u64,
}

impl SparseBufferMemory {
    pub fn encode(self, writer: &mut Writer) {
        writer.u32(self.buffer.raw());
        writer.u64(self.block_bytes);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            buffer: ObjectId::from_raw(reader.u32()?),
            block_bytes: reader.u64()?,
        })
    }
}
