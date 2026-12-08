use std::io::Write;
use std::path::{Path, PathBuf};

use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_image::{ImageAspect, ImageView, PixelFormat, Ycbcr, encode_exr, encode_png};
use lampas_model::vulkan::{Content, ContentLayer, ContentStage, Object};

use crate::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AspectChoice {
    Aspect(ImageAspect),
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
    if !content.is_complete() {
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
    write_content(capture, &content.content, selection, out, force)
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
        capture,
        &content.content,
        Selection {
            mip_level: 0,
            array_layer: 0,
            sample: 0,
            aspect: None,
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
            return Err(Error::NotImage);
        }
        let path = directory.join(format!("{}-buffer.raw", id.raw()));
        let exported = write_content(capture, &content.content, Selection::flat(), &path, force)?;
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
        let view = subresource.view()?;
        match depth_slice {
            Some(index) => {
                if depth < 2 {
                    return Err(Error::NotVolumetric { depth });
                }
                let path = directory.join(format!("{stem}-slice{index}.raw"));
                let exported = write_raw(&path, &view.plane(index)?.tight_bytes(), force)?;
                bytes += exported.bytes;
                files.push(path);
            }
            None if depth < 2 => {
                let path = directory.join(format!("{stem}.raw"));
                let exported = write_raw(&path, &view.tight_bytes(), force)?;
                bytes += exported.bytes;
                files.push(path);
            }
            None => {
                for index in 0..depth {
                    let path = directory.join(format!("{stem}-slice{index}.raw"));
                    let exported = write_raw(&path, &view.plane(index)?.tight_bytes(), force)?;
                    bytes += exported.bytes;
                    files.push(path);
                }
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
    let layout = format.aspect_layout(aspect).ok_or(Error::MissingAspect {
        id: 0,
        aspect: aspect.name(),
    })?;
    let extent = [width, height, 1];
    let view = ImageView::new(format, aspect, extent, layout.row_bytes(extent), data)?;
    write_view(&view, Extension::parse(out)?, out, force)
}

fn write_content(
    capture: &Capture,
    content: &Content,
    selection: Selection,
    out: &Path,
    force: bool,
) -> Result<Exported, Error> {
    let extension = Extension::parse(out)?;
    match content {
        Content::Buffer { data, .. } => {
            if selection.depth_slice.is_some() {
                return Err(Error::NotImage);
            }
            require_raw(out, extension)?;
            write_file(out, data, force)?;
            Ok(Exported {
                bytes: data.len() as u64,
                format: "buffer",
            })
        }
        Content::Memory { ranges, .. } => {
            if selection.depth_slice.is_some() {
                return Err(Error::NotImage);
            }
            require_raw(out, extension)?;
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
                return write_recombined(
                    capture, content, *image, *format, *extent, selection, extension, out, force,
                );
            }
            let subresource = Subresource::select(content, *image, *format, *extent, selection)?;
            match Placement::new(subresource.depth(), selection.depth_slice, extension)? {
                Placement::Volume => write_raw(out, &subresource.layer.data, force),
                Placement::Plane => write_view(&subresource.view()?, extension, out, force),
                Placement::One(index) => {
                    write_view(&subresource.view()?.plane(index)?, extension, out, force)
                }
                Placement::Rejected(slices) => Err(Error::MultiSlice {
                    path: out.to_path_buf(),
                    slices,
                    id: subresource.id.raw(),
                }),
            }
        }
    }
}

fn write_recombined(
    capture: &Capture,
    content: &Content,
    image: ObjectId,
    format: PixelFormat,
    extent: [u32; 3],
    selection: Selection,
    extension: Extension,
    out: &Path,
    force: bool,
) -> Result<Exported, Error> {
    if format.plane_count().is_none() {
        return Err(Error::MissingAspect {
            id: image.raw(),
            aspect: "plane",
        });
    }
    if selection.depth_slice.is_some() {
        return Err(Error::NotImage);
    }
    let extent = mip_extent(extent, selection.mip_level);
    let luma = plane_view(
        content,
        image,
        format,
        extent,
        selection,
        ImageAspect::Plane0,
        "plane 0",
    )?;
    let blue = plane_view(
        content,
        image,
        format,
        extent,
        selection,
        ImageAspect::Plane1,
        "plane 1",
    )?;
    let red = match plane_view(
        content,
        image,
        format,
        extent,
        selection,
        ImageAspect::Plane2,
        "plane 2",
    ) {
        Ok(view) => view,
        Err(_) if format.plane_count() == Some(3) => {
            return Err(Error::MissingSubresourceAspect {
                id: image.raw(),
                mip: selection.mip_level,
                layer: selection.array_layer,
                aspect: "plane 2",
            });
        }
        Err(_) => blue,
    };
    let converted = lampas_image::recombine(&luma, &blue, &red, ycbcr_of(capture, image, format))?;
    match extension {
        Extension::Raw => write_raw(out, &to_rgba8(&converted), force),
        Extension::Png => {
            let encoded = encode_png(converted.width, converted.height, &to_rgba8(&converted))?;
            write_file(out, &encoded, force)?;
            Ok(Exported {
                bytes: encoded.len() as u64,
                format: "png",
            })
        }
        Extension::Exr => {
            let encoded = encode_exr(converted.width, converted.height, &converted.pixels)?;
            write_file(out, &encoded, force)?;
            Ok(Exported {
                bytes: encoded.len() as u64,
                format: "exr",
            })
        }
    }
}

fn plane_view<'a>(
    content: &'a Content,
    image: ObjectId,
    format: PixelFormat,
    extent: [u32; 3],
    selection: Selection,
    aspect: ImageAspect,
    name: &'static str,
) -> Result<ImageView<'a>, Error> {
    let layer = content
        .layer_with_aspect(
            selection.mip_level,
            selection.array_layer,
            selection.sample,
            aspect,
        )
        .ok_or_else(|| Error::MissingSubresourceAspect {
            id: image.raw(),
            mip: selection.mip_level,
            layer: selection.array_layer,
            aspect: name,
        })?;
    let plane_extent = mip_extent(extent, selection.mip_level);
    Ok(ImageView::new(
        format,
        aspect,
        plane_extent,
        layer.row_pitch,
        &layer.data,
    )?)
}

fn ycbcr_of(capture: &Capture, image: ObjectId, format: PixelFormat) -> Ycbcr {
    if format.plane_count().is_none() {
        return Ycbcr::default();
    }
    for entry in capture.objects.iter() {
        let Object::ImageView(view) = &entry.object else {
            continue;
        };
        if view.image != image {
            continue;
        }
        let Some(conversion) = view.ycbcr_conversion else {
            continue;
        };
        let Some(Object::SamplerYcbcrConversion(conversion)) =
            capture.objects.get(conversion).map(|entry| &entry.object)
        else {
            continue;
        };
        return Ycbcr {
            model: conversion.model,
            range: conversion.range,
        };
    }
    Ycbcr::default()
}

fn to_rgba8(image: &lampas_image::FloatImage) -> Vec<u8> {
    image
        .pixels
        .iter()
        .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect()
}

fn require_raw(out: &Path, extension: Extension) -> Result<(), Error> {
    match extension {
        Extension::Raw => Ok(()),
        extension => Err(Error::UnsupportedExtension {
            path: out.to_path_buf(),
            extension: extension.name().to_owned(),
        }),
    }
}

fn write_view(
    view: &ImageView<'_>,
    extension: Extension,
    out: &Path,
    force: bool,
) -> Result<Exported, Error> {
    match extension {
        Extension::Raw => write_raw(out, &view.tight_bytes(), force),
        Extension::Png => {
            let image = view.to_rgba8()?;
            let encoded = encode_png(image.width, image.height, &image.pixels)?;
            write_file(out, &encoded, force)?;
            Ok(Exported {
                bytes: encoded.len() as u64,
                format: "png",
            })
        }
        Extension::Exr => {
            let image = view.to_rgba32f()?;
            let encoded = encode_exr(image.width, image.height, &image.pixels)?;
            write_file(out, &encoded, force)?;
            Ok(Exported {
                bytes: encoded.len() as u64,
                format: "exr",
            })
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
    lampas_image::mip_extent(extent, mip_level)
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
            Some(_) if depth < 2 => Err(Error::NotVolumetric { depth }),
            Some(index) => Ok(Self::One(index)),
            None if depth < 2 => Ok(Self::Plane),
            None if extension == Extension::Raw => Ok(Self::Volume),
            None => Ok(Self::Rejected(depth)),
        }
    }
}

struct Subresource<'a> {
    id: ObjectId,
    format: PixelFormat,
    aspect: ImageAspect,
    extent: [u32; 3],
    layer: &'a ContentLayer,
}

impl<'a> Subresource<'a> {
    fn build(
        id: ObjectId,
        format: PixelFormat,
        layer: &'a ContentLayer,
        extent: [u32; 3],
    ) -> Result<Self, Error> {
        if format.aspect_layout(layer.aspect).is_none() {
            return Err(Error::MissingAspect {
                id: id.raw(),
                aspect: layer.aspect.name(),
            });
        }
        Ok(Self {
            id,
            format,
            aspect: layer.aspect,
            extent,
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

    fn view(&self) -> Result<ImageView<'a>, Error> {
        Ok(ImageView::new(
            self.format,
            self.aspect,
            self.extent,
            self.layer.row_pitch,
            &self.layer.data,
        )?)
    }
}
