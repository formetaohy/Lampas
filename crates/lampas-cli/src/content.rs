use std::io::Write;
use std::path::{Path, PathBuf};

use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_image::{ImageAspect, PixelFormat};
use lampas_model::vulkan::{Content, ContentLayer, ContentStage};

use crate::Error;
use crate::slice::{self, Volume};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AspectChoice {
    Aspect(ImageAspect),
    /// Recombine every plane of a multi-planar image into RGB.
    Recombined,
}

pub struct Exported {
    pub bytes: u64,
    pub format: &'static str,
}

pub struct ExportedSet {
    pub files: Vec<PathBuf>,
    pub bytes: u64,
}

#[derive(Clone, Copy)]
pub struct Selection {
    pub mip_level: u32,
    pub array_layer: u32,
    pub sample: u32,
    pub aspect: Option<AspectChoice>,
    pub depth_slice: Option<u32>,
}

pub fn target(
    capture: &Capture,
    capture_path: &Path,
    frame: u32,
    id: Option<u32>,
) -> Result<ObjectId, Error> {
    match id {
        Some(id) => {
            let target = ObjectId::from_raw(id);
            if capture.objects.get(target).is_none() {
                return Err(Error::MissingResource {
                    path: capture_path.to_path_buf(),
                    resource: id,
                });
            }
            Ok(target)
        }
        None => capture
            .presented_image(frame)
            .ok_or_else(|| Error::NoPresentedImage(capture_path.to_path_buf())),
    }
}

fn snapshot(
    capture: &Capture,
    frame: u32,
    id: ObjectId,
    stage: ContentStage,
) -> Result<&lampas_model::vulkan::ContentSnapshot, Error> {
    let content = capture
        .content_at(frame, id, stage)
        .ok_or(Error::MissingContent(id.raw(), stage))?;
    if !content.complete {
        return Err(Error::IncompleteContent(id.raw()));
    }
    Ok(content)
}

pub fn export(
    capture: &Capture,
    capture_path: &Path,
    frame: u32,
    id: Option<u32>,
    stage: ContentStage,
    selection: Selection,
    out: &Path,
    force: bool,
) -> Result<Exported, Error> {
    let id = target(capture, capture_path, frame, id)?;
    let content = snapshot(capture, frame, id, stage)?;
    write_content(&content.content, selection, out, force)
}

pub fn export_presented(
    capture: &Capture,
    capture_path: &Path,
    frame: u32,
    out: &Path,
    force: bool,
) -> Result<Exported, Error> {
    let image = capture
        .presented_image(frame)
        .ok_or_else(|| Error::NoPresentedImage(capture_path.to_path_buf()))?;
    let content = snapshot(capture, frame, image, ContentStage::End)?;
    write_content(
        &content.content,
        Selection {
            mip_level: 0,
            array_layer: 0,
            sample: 0,
            aspect: Some(AspectChoice::Aspect(ImageAspect::Color)),
            depth_slice: None,
        },
        out,
        force,
    )
}

pub fn export_all(
    capture: &Capture,
    capture_path: &Path,
    frame: u32,
    id: Option<u32>,
    stage: ContentStage,
    aspect: Option<AspectChoice>,
    depth_slice: Option<u32>,
    directory: &Path,
    force: bool,
) -> Result<ExportedSet, Error> {
    let id = target(capture, capture_path, frame, id)?;
    let content = snapshot(capture, frame, id, stage)?;
    std::fs::create_dir_all(directory)?;
    let Content::Image {
        image,
        format,
        extent,
        layers,
        ..
    } = &content.content
    else {
        if depth_slice.is_some() {
            return Err(slice::Error::NotImage.into());
        }
        let path = directory.join(format!("{}-buffer.raw", id.raw()));
        let exported = write_content(&content.content, Selection::flat(), &path, force)?;
        return Ok(ExportedSet {
            files: vec![path],
            bytes: exported.bytes,
        });
    };
    let mut files = Vec::with_capacity(layers.len());
    let mut bytes = 0u64;
    for layer in layers {
        if let Some(requested) = aspect
            && let AspectChoice::Aspect(chosen) = requested
            && chosen != layer.aspect
        {
            continue;
        }
        let subresource =
            Subresource::build(*image, *format, layer, mip_extent(*extent, layer.mip_level))?;
        let stem = subresource.stem();
        let depth = subresource.depth();
        if let Some(index) = depth_slice {
            if depth < 2 {
                return Err(slice::Error::NotVolumetric { depth }.into());
            }
            if index >= depth {
                return Err(slice::Error::OutOfDepth {
                    slice: index,
                    depth,
                }
                .into());
            }
            let path = directory.join(format!("{stem}-slice{index}.raw"));
            let exported = write_raw(&path, &subresource.volume()?.slice(index)?.bytes, force)?;
            bytes += exported.bytes;
            files.push(path);
        } else if depth < 2 {
            let path = directory.join(format!("{stem}.raw"));
            let exported = write_raw(&path, &layer.data, force)?;
            bytes += exported.bytes;
            files.push(path);
        } else {
            let volume = subresource.volume()?;
            for index in 0..depth {
                let path = directory.join(format!("{stem}-slice{index}.raw"));
                let exported = write_raw(&path, &volume.slice(index)?.bytes, force)?;
                bytes += exported.bytes;
                files.push(path);
            }
        }
    }
    if files.is_empty() {
        if let Some(AspectChoice::Aspect(chosen)) = aspect
            && layers.iter().any(|layer| layer.aspect != chosen)
        {
            return Err(Error::MissingAspect {
                id: id.raw(),
                aspect: chosen.name(),
            });
        }
        return Err(Error::MissingContent(id.raw(), stage));
    }
    Ok(ExportedSet { files, bytes })
}

pub fn write_image(
    width: u32,
    height: u32,
    format: PixelFormat,
    aspect: ImageAspect,
    data: &[u8],
    out: &Path,
    force: bool,
) -> Result<Exported, Error> {
    Plane {
        format,
        aspect,
        bytes: data,
        metrics: format
            .aspect_layout(aspect)
            .ok_or(Error::MissingAspect {
                id: 0,
                aspect: aspect.name(),
            })?
            .metrics([width, height, 1]),
        row_pitch: format
            .aspect_layout(aspect)
            .map(|layout| layout.metrics([width, height, 1]).row_bytes)
            .unwrap_or_else(|| format.row_pitch(width)),
    }
    .write(Extension::parse(out)?, out, force)
}

fn write_content(
    content: &Content,
    selection: Selection,
    out: &Path,
    force: bool,
) -> Result<Exported, Error> {
    let extension = Extension::parse(out)?;
    match content {
        Content::Buffer { data, .. } => {
            if selection.depth_slice.is_some() {
                return Err(slice::Error::NotImage.into());
            }
            if extension != Extension::Raw {
                return Err(Error::UnsupportedExtension {
                    path: out.to_path_buf(),
                    extension: extension.name().to_owned(),
                });
            }
            write_file(out, data, force)?;
            Ok(Exported {
                bytes: data.len() as u64,
                format: "buffer",
            })
        }
        Content::Memory { ranges, .. } => {
            if selection.depth_slice.is_some() {
                return Err(slice::Error::NotImage.into());
            }
            if extension != Extension::Raw {
                return Err(Error::UnsupportedExtension {
                    path: out.to_path_buf(),
                    extension: extension.name().to_owned(),
                });
            }
            let bytes: u64 = ranges.iter().map(|range| range.data.len() as u64).sum();
            let mut flattened = Vec::with_capacity(bytes as usize);
            for range in ranges {
                flattened.extend_from_slice(&range.data);
            }
            write_file(out, &flattened, force)?;
            Ok(Exported {
                bytes,
                format: "memory",
            })
        }
        Content::Image {
            image,
            format,
            extent,
            ..
        } => {
            if selection.aspect == Some(AspectChoice::Recombined) {
                if format.plane_count().is_none() {
                    return Err(Error::MissingAspect {
                        id: image.raw(),
                        aspect: "plane",
                    });
                }
                return Recombined::of(
                    content,
                    *image,
                    *format,
                    *extent,
                    selection.mip_level,
                    selection.array_layer,
                )?
                .write(extension, out, force);
            }
            let subresource = Subresource::select(content, *image, *format, *extent, selection)?;
            match Placement::new(subresource.depth(), selection.depth_slice, extension)? {
                Placement::Volume => write_raw(out, &subresource.layer.data, force),
                Placement::Plane => subresource.plane().write(extension, out, force),
                Placement::Rejected(slices) => Err(Error::MultiSlice {
                    path: out.to_path_buf(),
                    slices,
                    id: subresource.id.raw(),
                }),
                Placement::One(index) => {
                    let extracted = subresource.volume()?.slice(index)?;
                    Plane {
                        format: subresource.format,
                        aspect: subresource.aspect,
                        bytes: &extracted.bytes,
                        metrics: lampas_image::PlaneMetrics {
                            columns: extracted.width,
                            rows: extracted.height,
                            depth: 1,
                            row_bytes: extracted.row_pitch,
                            element_bytes: subresource.metrics.element_bytes,
                        },
                        row_pitch: extracted.row_pitch,
                    }
                    .write(extension, out, force)
                }
            }
        }
    }
}

struct Recombined<'a> {
    format: PixelFormat,
    luma: &'a [u8],
    chroma_blue: &'a [u8],
    chroma_red: &'a [u8],
    luma_pitch: u32,
    chroma_pitch: u32,
    width: u32,
    height: u32,
}

impl<'a> Recombined<'a> {
    fn of(
        content: &'a Content,
        id: ObjectId,
        format: PixelFormat,
        extent: [u32; 3],
        mip_level: u32,
        array_layer: u32,
    ) -> Result<Self, Error> {
        let luma = content
            .layer_with_aspect(mip_level, array_layer, 0, ImageAspect::Plane0)
            .ok_or(Error::MissingSubresourceAspect {
                id: id.raw(),
                mip: mip_level,
                layer: array_layer,
                aspect: "plane 0",
            })?;
        let blue = content
            .layer_with_aspect(mip_level, array_layer, 0, ImageAspect::Plane1)
            .ok_or(Error::MissingSubresourceAspect {
                id: id.raw(),
                mip: mip_level,
                layer: array_layer,
                aspect: "plane 1",
            })?;
        let extent = format.aspect_extent(mip_extent(extent, mip_level), ImageAspect::Plane0);
        let red = match content.layer_with_aspect(mip_level, array_layer, 0, ImageAspect::Plane2) {
            Some(red) => red,
            None if format.plane_count() == Some(3) => {
                return Err(Error::MissingSubresourceAspect {
                    id: id.raw(),
                    mip: mip_level,
                    layer: array_layer,
                    aspect: "plane 2",
                });
            }
            None => blue,
        };
        let (Some(luma_layout), Some(chroma_layout)) = (
            format.aspect_layout(ImageAspect::Plane0),
            format.aspect_layout(ImageAspect::Plane1),
        ) else {
            return Err(Error::MissingAspect {
                id: id.raw(),
                aspect: "plane",
            });
        };
        let chroma_metrics = chroma_layout.metrics(extent);
        Ok(Self {
            format,
            luma: &luma.data,
            chroma_blue: &blue.data,
            chroma_red: &red.data,
            luma_pitch: luma.row_pitch.max(luma_layout.metrics(extent).row_bytes),
            chroma_pitch: blue.row_pitch.max(chroma_metrics.row_bytes),
            width: extent[0],
            height: extent[1],
        })
    }

    fn write(&self, extension: Extension, out: &Path, force: bool) -> Result<Exported, Error> {
        let rgba = lampas_image::recombine(&lampas_image::Planes {
            format: self.format,
            luma: self.luma,
            luma_pitch: self.luma_pitch,
            chroma_blue: self.chroma_blue,
            chroma_red: self.chroma_red,
            chroma_pitch: self.chroma_pitch,
            width: self.width,
            height: self.height,
        })?;
        match extension {
            Extension::Raw => write_raw(out, &rgba, force),
            Extension::Png => {
                let encoded = lampas_image::encode_png(self.width, self.height, &rgba)?;
                write_file(out, &encoded, force)?;
                Ok(Exported {
                    bytes: encoded.len() as u64,
                    format: "png",
                })
            }
            Extension::Exr => {
                let floats = rgba_to_float(&rgba);
                let encoded = lampas_image::encode_exr(self.width, self.height, &floats)?;
                write_file(out, &encoded, force)?;
                Ok(Exported {
                    bytes: encoded.len() as u64,
                    format: "exr",
                })
            }
        }
    }
}

fn rgba_to_float(rgba: &[u8]) -> Vec<f32> {
    rgba.iter().map(|value| f32::from(*value) / 255.0).collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Extension {
    Raw,
    Png,
    Exr,
}

impl Extension {
    fn parse(out: &Path) -> Result<Self, Error> {
        let extension = out
            .extension()
            .and_then(|value| value.to_str())
            .ok_or_else(|| Error::MissingExtension {
                path: out.to_path_buf(),
            })?
            .to_lowercase();
        match extension.as_str() {
            "raw" => Ok(Self::Raw),
            "png" => Ok(Self::Png),
            "exr" => Ok(Self::Exr),
            _ => Err(Error::UnsupportedExtension {
                path: out.to_path_buf(),
                extension,
            }),
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Png => "png",
            Self::Exr => "exr",
        }
    }
}

#[derive(Clone, Copy)]
enum Placement {
    Plane,
    Volume,
    Rejected(u32),
    One(u32),
}

impl Placement {
    fn new(depth: u32, depth_slice: Option<u32>, extension: Extension) -> Result<Self, Error> {
        match depth_slice {
            Some(_) if depth < 2 => Err(slice::Error::NotVolumetric { depth }.into()),
            Some(index) => Ok(Self::One(index)),
            None if depth < 2 => Ok(Self::Plane),
            None if extension == Extension::Raw => Ok(Self::Volume),
            None => Ok(Self::Rejected(depth)),
        }
    }
}

impl Selection {
    const fn flat() -> Self {
        Self {
            mip_level: 0,
            array_layer: 0,
            sample: 0,
            aspect: None,
            depth_slice: None,
        }
    }
}

struct Plane<'a> {
    format: PixelFormat,
    aspect: ImageAspect,
    bytes: &'a [u8],
    metrics: lampas_image::PlaneMetrics,
    row_pitch: u32,
}

impl Plane<'_> {
    fn write(&self, extension: Extension, out: &Path, force: bool) -> Result<Exported, Error> {
        match extension {
            Extension::Raw => write_raw(out, self.bytes, force),
            Extension::Png => {
                let rgba = self.format.to_rgba8_aspect(
                    self.aspect,
                    self.bytes,
                    self.metrics,
                    self.row_pitch,
                )?;
                let encoded =
                    lampas_image::encode_png(self.metrics.columns, self.metrics.rows, &rgba)?;
                write_file(out, &encoded, force)?;
                Ok(Exported {
                    bytes: encoded.len() as u64,
                    format: "png",
                })
            }
            Extension::Exr => {
                let rgba = self.format.to_rgba32f_aspect(
                    self.aspect,
                    self.bytes,
                    self.metrics,
                    self.row_pitch,
                )?;
                let encoded =
                    lampas_image::encode_exr(self.metrics.columns, self.metrics.rows, &rgba)?;
                write_file(out, &encoded, force)?;
                Ok(Exported {
                    bytes: encoded.len() as u64,
                    format: "exr",
                })
            }
        }
    }
}

struct Subresource<'a> {
    id: ObjectId,
    format: PixelFormat,
    aspect: ImageAspect,
    extent: [u32; 3],
    metrics: lampas_image::PlaneMetrics,
    layer: &'a ContentLayer,
}

impl<'a> Subresource<'a> {
    fn build(
        id: ObjectId,
        format: PixelFormat,
        layer: &'a ContentLayer,
        image_extent: [u32; 3],
    ) -> Result<Self, Error> {
        let layout = format
            .aspect_layout(layer.aspect)
            .ok_or(Error::MissingAspect {
                id: id.raw(),
                aspect: layer.aspect.name(),
            })?;
        Ok(Self {
            id,
            format,
            aspect: layer.aspect,
            extent: layout.extent(image_extent),
            metrics: layout.metrics(image_extent),
            layer,
        })
    }

    fn select(
        content: &'a Content,
        id: ObjectId,
        format: PixelFormat,
        extent: [u32; 3],
        selection: Selection,
    ) -> Result<Self, Error> {
        let aspects = content.aspects(selection.mip_level, selection.array_layer);
        let aspect = match selection.aspect {
            Some(AspectChoice::Aspect(aspect)) => aspect,
            Some(AspectChoice::Recombined) | None => aspects
                .first()
                .copied()
                .or_else(|| format.is_multiplanar().then_some(ImageAspect::Plane0))
                .unwrap_or(ImageAspect::Color),
        };
        let layer = content
            .layer_with_aspect(
                selection.mip_level,
                selection.array_layer,
                selection.sample,
                aspect,
            )
            .ok_or_else(|| {
                if aspects.is_empty() {
                    Error::MissingSubresource {
                        id: id.raw(),
                        mip: selection.mip_level,
                        layer: selection.array_layer,
                    }
                } else {
                    Error::MissingSubresourceAspect {
                        id: id.raw(),
                        mip: selection.mip_level,
                        layer: selection.array_layer,
                        aspect: aspect.name(),
                    }
                }
            })?;
        Self::build(id, format, layer, mip_extent(extent, selection.mip_level))
    }

    const fn depth(&self) -> u32 {
        self.extent[2]
    }

    fn stem(&self) -> String {
        if self.layer.sample > 0 {
            format!(
                "{}-mip{}-layer{}-sample{}-{}",
                self.id.raw(),
                self.layer.mip_level,
                self.layer.array_layer,
                self.layer.sample,
                self.aspect.name()
            )
        } else {
            format!(
                "{}-mip{}-layer{}-{}",
                self.id.raw(),
                self.layer.mip_level,
                self.layer.array_layer,
                self.aspect.name()
            )
        }
    }

    fn volume(&self) -> Result<Volume<'a>, Error> {
        Ok(Volume::new(
            self.format,
            self.aspect,
            self.extent,
            self.layer.row_pitch,
            &self.layer.data,
        )?)
    }

    fn plane(&self) -> Plane<'_> {
        Plane {
            format: self.format,
            aspect: self.aspect,
            bytes: &self.layer.data,
            metrics: self.metrics,
            row_pitch: self.layer.row_pitch,
        }
    }
}

fn write_raw(out: &Path, data: &[u8], force: bool) -> Result<Exported, Error> {
    write_file(out, data, force)?;
    Ok(Exported {
        bytes: data.len() as u64,
        format: "image",
    })
}

pub(crate) fn write_file(out: &Path, data: &[u8], force: bool) -> Result<(), Error> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true);
    if force {
        options.create(true).truncate(true);
    } else {
        options.create_new(true);
    }
    let mut file = match options.open(out) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            return Err(Error::DestinationExists {
                path: out.to_path_buf(),
            });
        }
        Err(error) => return Err(Error::Io(error)),
    };
    file.write_all(data)?;
    Ok(())
}

fn mip_extent(extent: [u32; 3], mip_level: u32) -> [u32; 3] {
    let shift = |value: u32| value.checked_shr(mip_level).unwrap_or(0).max(1);
    [shift(extent[0]), shift(extent[1]), shift(extent[2])]
}
