use std::collections::{BTreeMap, BTreeSet};

use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_image::{ImageAspect, PixelFormat};
use lampas_model::vulkan::Object;

use crate::error::Error;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Source {
    pub image: ObjectId,
    pub aspect: ImageAspect,
    pub mip_level: u32,
    pub array_layer: u32,
}

#[derive(Clone, Debug)]
pub struct Stop {
    pub ordinal: u32,
    pub sources: Vec<Source>,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub origin: [u32; 2],
    pub stops: Vec<Stop>,
}

#[derive(Clone, Debug)]
pub struct Reading {
    pub source: Source,
    pub samples: Vec<Vec<u8>>,
}

#[derive(Clone, Debug, Default)]
pub struct Values {
    pub stops: Vec<Vec<Reading>>,
}

#[derive(Clone, Copy, Debug)]
pub struct Target {
    pub source: Source,
    pub offset: u64,
    pub samples: u32,
    pub packing: Option<lampas_multisample::SamplePacking>,
    pub texel_bytes: u32,
    pub view_format: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Slots {
    pub total: u64,
    pub stops: Vec<Vec<Target>>,
}

const ALIGNMENT: u64 = 16;

fn align(value: u64) -> u64 {
    value.div_ceil(ALIGNMENT) * ALIGNMENT
}

impl Target {
    pub fn slot_bytes(self) -> u64 {
        match self.packing {
            Some(packing) => packing.padded_plane_bytes(1, 1).max(4) * u64::from(self.samples),
            None => u64::from(self.texel_bytes),
        }
    }
}

impl Plan {
    pub fn images(&self) -> BTreeSet<ObjectId> {
        self.stops
            .iter()
            .flat_map(|stop| stop.sources.iter().map(|source| source.image))
            .collect()
    }

    fn ordinals(&self) -> BTreeMap<u32, usize> {
        let mut ordinals = BTreeMap::new();
        for (index, stop) in self.stops.iter().enumerate() {
            ordinals.insert(stop.ordinal, index);
        }
        ordinals
    }

    pub fn schedule(&self) -> BTreeMap<u32, usize> {
        self.ordinals()
    }

    pub fn slots(&self, capture: &Capture) -> Result<Slots, Error> {
        let mut slots = Slots::default();
        for stop in &self.stops {
            let mut targets = Vec::with_capacity(stop.sources.len());
            for source in &stop.sources {
                let Some(Object::Image(image)) =
                    capture.objects.get(source.image).map(|entry| &entry.object)
                else {
                    return Err(Error::MissingObject(source.image.raw()));
                };
                let format =
                    PixelFormat::from_vulkan_code(image.format).ok_or(Error::UnreadableFormat {
                        id: source.image,
                        format: "unknown",
                    })?;
                let texel_bytes =
                    format
                        .aspect_bytes(source.aspect)
                        .ok_or(Error::UnreadableFormat {
                            id: source.image,
                            format: format.name(),
                        })?;
                let packing = if image.samples > 1 {
                    Some(
                        lampas_multisample::SamplePacking::of(format, source.aspect).ok_or(
                            Error::UnreadableSample {
                                id: source.image,
                                format: format.name(),
                                aspect: source.aspect.name(),
                            },
                        )?,
                    )
                } else {
                    None
                };
                let view_format = match packing {
                    Some(lampas_multisample::SamplePacking::Color { texel_bytes }) => {
                        lampas_multisample::color_view_format(texel_bytes).ok_or(
                            Error::UnreadableSample {
                                id: source.image,
                                format: format.name(),
                                aspect: source.aspect.name(),
                            },
                        )?
                    }
                    _ => image.format,
                };
                targets.push(Target {
                    source: *source,
                    offset: slots.total,
                    samples: image.samples.max(1),
                    packing,
                    texel_bytes,
                    view_format,
                });
                let last = targets.last().expect("lampas probe target was just pushed");
                slots.total = align(slots.total + last.slot_bytes().max(1));
            }
            slots.stops.push(targets);
        }
        Ok(slots)
    }
}
