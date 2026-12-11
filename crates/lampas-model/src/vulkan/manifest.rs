use lampas_core::binary::{Reader, Writer};

use crate::error::{Error, Result};

pub const DEDUP_BLOCK_BYTES: u64 = 64 << 10;
pub const DEDUP_KEY_BYTES: usize = 16;

pub enum ManifestStep {
    Bytes {
        start: usize,
        len: usize,
    },
    Blocks {
        data_len: u64,
        keys: Vec<[u8; DEDUP_KEY_BYTES]>,
    },
}

pub fn block_count(data_len: u64) -> u64 {
    data_len.div_ceil(DEDUP_BLOCK_BYTES)
}

fn key_count(reader: &mut Reader<'_>, data_len: u64) -> Result<Vec<[u8; DEDUP_KEY_BYTES]>> {
    let count = reader.count()? as u64;
    if count != block_count(data_len) {
        return Err(Error::OutOfRange {
            kind: "dedup block count",
            value: count,
            limit: block_count(data_len),
        });
    }
    let mut keys = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let bytes = reader.slice(DEDUP_KEY_BYTES)?;
        keys.push(bytes.try_into().expect("lampas dedup key length is fixed"));
    }
    Ok(keys)
}

pub fn parse_manifest(data: &[u8]) -> Result<Vec<ManifestStep>> {
    let mut reader = Reader::new(data);
    let mut steps = Vec::new();
    let start = reader.position();
    reader.u8()?;
    let layouts = reader.count()?;
    for _ in 0..layouts {
        reader.slice(24)?;
    }
    let gaps = reader.count()?;
    for _ in 0..gaps {
        reader.u8()?;
    }
    steps.push(ManifestStep::Bytes {
        start,
        len: reader.position() - start,
    });
    let tag = reader.u8()?;
    match tag {
        0 => {
            let start = reader.position() - 1;
            reader.u32()?;
            let data_len = u64::from(reader.u32()?);
            let header_end = reader.position();
            steps.push(ManifestStep::Bytes {
                start,
                len: header_end - start,
            });
            let keys = key_count(&mut reader, data_len)?;
            steps.push(ManifestStep::Blocks { data_len, keys });
        }
        1 => {
            let start = reader.position() - 1;
            reader.u32()?;
            reader.u32()?;
            for _ in 0..3 {
                reader.u32()?;
            }
            reader.u32()?;
            match reader.u8()? {
                0 => {}
                1 => {
                    reader.u32()?;
                }
                value => {
                    return Err(Error::UnknownTag {
                        kind: "content samples",
                        value: u32::from(value),
                    });
                }
            }
            let layers = reader.count()?;
            steps.push(ManifestStep::Bytes {
                start,
                len: reader.position() - start,
            });
            for _ in 0..layers {
                let start = reader.position();
                reader.u32()?;
                reader.u32()?;
                reader.u32()?;
                reader.u8()?;
                reader.u32()?;
                let data_len = u64::from(reader.u32()?);
                steps.push(ManifestStep::Bytes {
                    start,
                    len: reader.position() - start,
                });
                let keys = key_count(&mut reader, data_len)?;
                steps.push(ManifestStep::Blocks { data_len, keys });
            }
        }
        2 => {
            let start = reader.position() - 1;
            reader.u32()?;
            let ranges = reader.count()?;
            steps.push(ManifestStep::Bytes {
                start,
                len: reader.position() - start,
            });
            for _ in 0..ranges {
                let start = reader.position();
                reader.u64()?;
                let data_len = u64::from(reader.u32()?);
                steps.push(ManifestStep::Bytes {
                    start,
                    len: reader.position() - start,
                });
                let keys = key_count(&mut reader, data_len)?;
                steps.push(ManifestStep::Blocks { data_len, keys });
            }
        }
        value => {
            return Err(Error::UnknownTag {
                kind: "content",
                value: u32::from(value),
            });
        }
    }
    reader.finish()?;
    Ok(steps)
}

pub enum ExpandFailure<E> {
    Manifest(Error),
    Resolve(E),
}

impl<E: std::fmt::Debug> std::fmt::Debug for ExpandFailure<E> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Manifest(error) => write!(formatter, "manifest: {error:?}"),
            Self::Resolve(error) => write!(formatter, "resolve: {error:?}"),
        }
    }
}

pub fn expand_manifest<E>(
    data: &[u8],
    mut resolve: impl FnMut(&[u8; DEDUP_KEY_BYTES]) -> std::result::Result<std::sync::Arc<Vec<u8>>, E>,
) -> std::result::Result<Vec<u8>, ExpandFailure<E>> {
    let steps = parse_manifest(data).map_err(ExpandFailure::Manifest)?;
    let mut out = Vec::new();
    for step in &steps {
        match step {
            ManifestStep::Bytes { start, len } => {
                out.extend_from_slice(&data[*start..*start + *len]);
            }
            ManifestStep::Blocks { data_len, keys } => {
                let mut written = 0u64;
                for key in keys {
                    let block = resolve(key).map_err(ExpandFailure::Resolve)?;
                    let expect = (*data_len - written).min(DEDUP_BLOCK_BYTES);
                    if block.len() as u64 != expect {
                        return Err(ExpandFailure::Manifest(Error::OutOfRange {
                            kind: "dedup block length",
                            value: block.len() as u64,
                            limit: expect,
                        }));
                    }
                    out.extend_from_slice(&block);
                    written += block.len() as u64;
                }
                if written != *data_len {
                    return Err(ExpandFailure::Manifest(Error::OutOfRange {
                        kind: "dedup run length",
                        value: written,
                        limit: *data_len,
                    }));
                }
            }
        }
    }
    Ok(out)
}

pub fn encode_run_keys(writer: &mut Writer, keys: &[[u8; DEDUP_KEY_BYTES]]) {
    writer
        .u32(u32::try_from(keys.len()).expect("lampas dedup block count fits the capture format"));
    for key in keys {
        writer.bytes(key);
    }
}
