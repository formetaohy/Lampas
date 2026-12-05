use std::path::Path;

use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_image::ImageAspect;
use lampas_model::vulkan::{Content, ContentStage};

use crate::Error;

pub struct Exported {
    pub bytes: u64,
    pub format: &'static str,
}

pub fn target(capture: &Capture, capture_path: &Path, id: Option<u32>) -> Result<ObjectId, Error> {
    match id {
        Some(id) => Ok(ObjectId::from_raw(id)),
        None => capture
            .presented_image()
            .ok_or_else(|| Error::NoPresentedImage(capture_path.to_path_buf())),
    }
}

pub fn export(
    capture: &Capture,
    capture_path: &Path,
    id: Option<u32>,
    stage: ContentStage,
    mip: u32,
    layer: u32,
    aspect: Option<ImageAspect>,
    out: &Path,
) -> Result<Exported, Error> {
    let id = match id {
        Some(id) => ObjectId::from_raw(id),
        None => capture
            .presented_image()
            .ok_or_else(|| Error::NoPresentedImage(capture_path.to_path_buf()))?,
    };
    let content = capture
        .content_at(id, stage)
        .ok_or(Error::MissingContent(id.raw(), stage))?;
    write_content(&content.content, mip, layer, aspect, out)
}

pub struct ExportedSet {
    pub files: Vec<std::path::PathBuf>,
    pub bytes: u64,
}

pub fn export_all(
    capture: &Capture,
    capture_path: &Path,
    id: Option<u32>,
    stage: ContentStage,
    aspect: Option<ImageAspect>,
    directory: &Path,
) -> Result<ExportedSet, Error> {
    let id = target(capture, capture_path, id)?;
    let content = capture
        .content_at(id, stage)
        .ok_or(Error::MissingContent(id.raw(), stage))?;
    std::fs::create_dir_all(directory)?;
    let Content::Image { extent, layers, .. } = &content.content else {
        let path = directory.join(format!("{}-buffer.raw", id.raw()));
        let exported = write_content(&content.content, 0, 0, aspect, &path)?;
        return Ok(ExportedSet {
            files: vec![path],
            bytes: exported.bytes,
        });
    };
    let mut files = Vec::with_capacity(layers.len());
    let mut bytes = 0;
    for layer in layers {
        if let Some(chosen) = aspect
            && chosen != layer.aspect
        {
            continue;
        }
        let width = (extent[0] >> layer.mip_level).max(1);
        let height = (extent[1] >> layer.mip_level).max(1);
        if width == 0 || height == 0 {
            continue;
        }
        let path = directory.join(format!(
            "{}-mip{}-layer{}-{}.raw",
            id.raw(),
            layer.mip_level,
            layer.array_layer,
            layer.aspect.name()
        ));
        std::fs::write(&path, &layer.data)?;
        bytes += layer.data.len() as u64;
        files.push(path);
    }
    if files.is_empty() {
        return Err(Error::MissingContent(id.raw(), stage));
    }
    Ok(ExportedSet { files, bytes })
}

pub fn export_presented(
    capture: &Capture,
    capture_path: &Path,
    out: &Path,
) -> Result<Exported, Error> {
    let image = capture
        .presented_image()
        .ok_or_else(|| Error::NoPresentedImage(capture_path.to_path_buf()))?;
    let content = capture
        .content_at(image, ContentStage::End)
        .ok_or(Error::MissingContent(image.raw(), ContentStage::End))?;
    write_content(&content.content, 0, 0, Some(ImageAspect::Color), out)
}

pub fn write_image(
    width: u32,
    height: u32,
    format: lampas_image::PixelFormat,
    data: &[u8],
    out: &Path,
) -> Result<Exported, Error> {
    let extension = out
        .extension()
        .and_then(|value| value.to_str())
        .ok_or_else(|| Error::MissingExtension {
            path: out.to_path_buf(),
        })?
        .to_lowercase();
    let row_pitch = format.row_pitch(width);
    match extension.as_str() {
        "raw" => {
            std::fs::write(out, data)?;
            Ok(Exported {
                bytes: data.len() as u64,
                format: "image",
            })
        }
        "png" => {
            let rgba = format.to_rgba8(data, width, height, row_pitch)?;
            let encoded = lampas_image::encode_png(width, height, &rgba)?;
            std::fs::write(out, &encoded)?;
            Ok(Exported {
                bytes: encoded.len() as u64,
                format: "png",
            })
        }
        "exr" => {
            let rgba = format.to_rgba32f(data, width, height, row_pitch)?;
            let encoded = lampas_image::encode_exr(width, height, &rgba)?;
            std::fs::write(out, &encoded)?;
            Ok(Exported {
                bytes: encoded.len() as u64,
                format: "exr",
            })
        }
        _ => Err(Error::UnsupportedExtension {
            path: out.to_path_buf(),
            extension,
        }),
    }
}

fn write_content(
    content: &Content,
    mip: u32,
    layer: u32,
    aspect: Option<ImageAspect>,
    out: &Path,
) -> Result<Exported, Error> {
    let extension = out
        .extension()
        .and_then(|value| value.to_str())
        .ok_or_else(|| Error::MissingExtension {
            path: out.to_path_buf(),
        })?
        .to_lowercase();
    let id = content.resource();
    match content {
        Content::Buffer { data, .. } => {
            if extension != "raw" {
                return Err(Error::UnsupportedExtension {
                    path: out.to_path_buf(),
                    extension,
                });
            }
            std::fs::write(out, data)?;
            Ok(Exported {
                bytes: data.len() as u64,
                format: "buffer",
            })
        }
        Content::Image { format, extent, .. } => {
            let aspects = content.aspects(mip, layer);
            let chosen = match aspect {
                Some(aspect) => aspect,
                None => aspects.first().copied().unwrap_or(ImageAspect::Color),
            };
            let subresource =
                content
                    .layer_with_aspect(mip, layer, chosen)
                    .ok_or(Error::MissingSubresource {
                        id: id.raw(),
                        mip,
                        layer,
                    })?;
            let width = (extent[0] >> mip).max(1);
            let height = (extent[1] >> mip).max(1);
            let slice = extent[2].max(1);
            match extension.as_str() {
                "raw" => {
                    std::fs::write(out, &subresource.data)?;
                    Ok(Exported {
                        bytes: subresource.data.len() as u64,
                        format: "image",
                    })
                }
                _ if slice > 1 => Err(Error::MultiSlice {
                    path: out.to_path_buf(),
                    slices: slice,
                    id: id.raw(),
                }),
                "png" => {
                    let rgba = format.to_rgba8_aspect(
                        chosen,
                        &subresource.data,
                        width,
                        height,
                        subresource.row_pitch,
                    )?;
                    let encoded = lampas_image::encode_png(width, height, &rgba)?;
                    std::fs::write(out, &encoded)?;
                    Ok(Exported {
                        bytes: encoded.len() as u64,
                        format: "png",
                    })
                }
                "exr" => {
                    let rgba = format.to_rgba32f_aspect(
                        chosen,
                        &subresource.data,
                        width,
                        height,
                        subresource.row_pitch,
                    )?;
                    let encoded = lampas_image::encode_exr(width, height, &rgba)?;
                    std::fs::write(out, &encoded)?;
                    Ok(Exported {
                        bytes: encoded.len() as u64,
                        format: "exr",
                    })
                }
                _ => Err(Error::UnsupportedExtension {
                    path: out.to_path_buf(),
                    extension,
                }),
            }
        }
    }
}
