use std::ops::Range;
use std::path::{Path, PathBuf};

use lampas_capture::{
    CHUNK_HEADER_LEN, ChunkId, ChunkStream, Section, SectionKind, decode_payload, ids, record_len,
};
use lampas_core::GraphicsApi;
use lampas_core::ObjectId;
use lampas_core::binary::{Reader as PayloadReader, Writer};
use lampas_image::{ImageAspect, PixelFormat};
use lampas_model::Record;
use lampas_model::codec::{get_bytes, get_uints, get_vec};
use lampas_model::vulkan::{
    Content, ContentLayer, ContentSamples, ContentSnapshot, ContentStage, LayoutRange, ResolveMode,
};

pub struct Migration {
    pub source_version: u32,
    pub sections: usize,
    pub chunks: u64,
    pub path: PathBuf,
}

#[derive(Debug)]
pub enum Error {
    Capture(lampas_capture::Error),
    Record(lampas_model::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Capture(error) => write!(formatter, "{error}"),
            Self::Record(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<lampas_capture::Error> for Error {
    fn from(error: lampas_capture::Error) -> Self {
        Self::Capture(error)
    }
}

impl From<lampas_model::Error> for Error {
    fn from(error: lampas_model::Error) -> Self {
        Self::Record(error)
    }
}

impl From<lampas_core::binary::Error> for Error {
    fn from(error: lampas_core::binary::Error) -> Self {
        Self::Record(lampas_model::Error::Binary(error))
    }
}

const LEGACY_HEADER_LEN: usize = 16;
const SUPPORTED_SOURCE_VERSION: u32 = 10;

struct RecordRange {
    kind: SectionKind,
    id: ChunkId,
    bytes: Range<usize>,
}

pub fn migrate(source: &Path, destination: &Path) -> Result<Migration, Error> {
    let bytes = std::fs::read(source).map_err(lampas_capture::Error::Io)?;
    let header = bytes
        .get(..LEGACY_HEADER_LEN)
        .ok_or(lampas_capture::Error::MissingEnd)?;
    if header[..8] != lampas_capture::MAGIC {
        return Err(lampas_capture::Error::Magic(
            header[..8].try_into().expect("legacy magic width"),
        )
        .into());
    }
    let source_version = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
    if source_version == lampas_core::FORMAT_VERSION {
        return Err(lampas_capture::Error::AlreadyCurrent(source_version).into());
    }
    if source_version != SUPPORTED_SOURCE_VERSION {
        return Err(lampas_capture::Error::MigrationSource(source_version).into());
    }
    let api = GraphicsApi::from_code(header[12]).ok_or(lampas_capture::Error::Api(header[12]))?;
    let ranges = scan(&bytes)?;
    let mut streams = [
        ChunkStream::new(),
        ChunkStream::new(),
        ChunkStream::new(),
        ChunkStream::new(),
    ];
    for range in &ranges {
        let payload = decode_payload(&bytes[range.bytes.clone()])?;
        let upgraded = upgrade(range.id, &payload)?;
        streams[range.kind as usize].push(range.id, &upgraded)?;
    }
    let usable: Vec<SectionKind> = SectionKind::ALL
        .into_iter()
        .filter(|kind| !streams[*kind as usize].is_empty())
        .collect();
    let mut sections = Vec::with_capacity(usable.len());
    for kind in &usable {
        sections.push(Section {
            kind: *kind,
            stream: &streams[*kind as usize],
        });
    }
    let path = lampas_capture::write(destination, api, &sections)?;
    Ok(Migration {
        source_version,
        sections: usable.len(),
        chunks: ranges.len() as u64,
        path,
    })
}

fn scan(bytes: &[u8]) -> Result<Vec<RecordRange>, Error> {
    let mut ranges = Vec::new();
    let mut cursor = LEGACY_HEADER_LEN;
    let mut open: Option<ChunkId> = None;
    loop {
        let raw = bytes
            .get(cursor..cursor + CHUNK_HEADER_LEN)
            .ok_or(lampas_capture::Error::MissingEnd)?;
        let id = ChunkId::from_raw(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
        let flags = raw[4];
        let part = u16::from_le_bytes([raw[5], raw[6]]);
        let last = raw[7];
        let end = cursor + record_len(raw).ok_or(lampas_capture::Error::MissingEnd)?;
        if end > bytes.len() {
            return Err(lampas_capture::Error::MissingEnd.into());
        }
        if id == ids::END {
            if open.is_some() {
                return Err(lampas_capture::Error::ChunkFlags { id }.into());
            }
            return Ok(ranges);
        }
        let kind = classify(id).ok_or(lampas_capture::Error::ChunkFlags { id })?;
        let fragmented = flags & lampas_capture::FLAG_FRAGMENT != 0;
        match open {
            None => {
                if fragmented && part != 0 {
                    return Err(lampas_capture::Error::ChunkFlags { id }.into());
                }
                ranges.push(RecordRange {
                    kind,
                    id,
                    bytes: cursor..end,
                });
                open = fragmented.then_some(id);
            }
            Some(current) => {
                if !fragmented || current != id {
                    return Err(lampas_capture::Error::ChunkFlags { id }.into());
                }
                let record = ranges
                    .last_mut()
                    .ok_or(lampas_capture::Error::ChunkFlags { id })?;
                record.bytes.end = end;
                if last == 1 {
                    open = None;
                }
            }
        }
        cursor = end;
    }
}

fn upgrade(id: ChunkId, payload: &[u8]) -> Result<Vec<u8>, Error> {
    if id == ids::CONTENT {
        return upgrade_content(payload);
    }
    let record = Record::decode(id, payload)?;
    Ok(record.encode()?)
}

fn upgrade_content(payload: &[u8]) -> Result<Vec<u8>, Error> {
    let mut reader = PayloadReader::new(payload);
    let stage = ContentStage::decode(&mut reader)?;
    let layouts = get_vec(&mut reader, LayoutRange::decode)?;
    let content = match reader.u8()? {
        0 => Content::Buffer {
            buffer: ObjectId::from_raw(reader.u32()?),
            data: get_bytes(&mut reader)?,
        },
        1 => {
            let image = ObjectId::from_raw(reader.u32()?);
            let code = reader.u32()?;
            let format = PixelFormat::from_vulkan_code(code)
                .ok_or(lampas_model::Error::UnknownPixelFormat { code })?;
            let extent = get_uints(&mut reader)?;
            let source_samples = reader.u32()?;
            let resolve = reader.u32()?;
            let samples = legacy_samples(source_samples, resolve)?;
            let layers = get_vec(&mut reader, legacy_layer)?;
            Content::Image {
                image,
                format,
                extent,
                source_samples,
                samples,
                layers,
            }
        }
        value => {
            return Err(lampas_model::Error::UnknownTag {
                kind: "content",
                value: u32::from(value),
            }
            .into());
        }
    };
    reader.finish()?;
    let mut writer = Writer::new();
    ContentSnapshot {
        stage,
        layouts,
        content,
    }
    .encode(&mut writer)?;
    Ok(writer.finish())
}

fn legacy_layer(reader: &mut PayloadReader<'_>) -> Result<ContentLayer, lampas_model::Error> {
    let mip_level = reader.u32()?;
    let array_layer = reader.u32()?;
    let code = reader.u8()?;
    let aspect = ImageAspect::from_code(code).ok_or(lampas_model::Error::UnknownTag {
        kind: "image aspect",
        value: u32::from(code),
    })?;
    Ok(ContentLayer {
        mip_level,
        array_layer,
        aspect,
        row_pitch: reader.u32()?,
        data: get_bytes(reader)?,
    })
}

fn legacy_samples(source_samples: u32, resolve: u32) -> Result<ContentSamples, Error> {
    if resolve != 0 {
        return ResolveMode::from_code(resolve as u8)
            .map(ContentSamples::Resolved)
            .ok_or(
                lampas_model::Error::UnknownTag {
                    kind: "resolve mode",
                    value: resolve,
                }
                .into(),
            );
    }
    Ok(if source_samples <= 1 {
        ContentSamples::Single
    } else {
        ContentSamples::Sampled {
            samples: source_samples,
        }
    })
}

fn classify(id: ChunkId) -> Option<SectionKind> {
    match id {
        ids::CAPTURE_INFO
        | ids::INSTANCE
        | ids::PHYSICAL_DEVICE
        | ids::DEVICE
        | ids::QUEUE
        | ids::OBJECT_CREATED
        | ids::OBJECT_DESTROYED
        | ids::OBJECT_NAMED
        | ids::OBJECT_MEMORY
        | ids::DESCRIPTOR_WRITE
        | ids::IMAGE_STATE
        | ids::WARNING => Some(SectionKind::Objects),
        ids::CONTENT | ids::CONTENT_HEADER | ids::CONTENT_SUMMARY => Some(SectionKind::Contents),
        ids::COMMAND_BUFFER | ids::COMMAND => Some(SectionKind::Recordings),
        ids::SUBMIT
        | ids::ACQUIRE
        | ids::PRESENT
        | ids::FRAME_BEGIN
        | ids::FRAME_END
        | ids::QUERY_TIMESTAMP => Some(SectionKind::Frames),
        _ => None,
    }
}
