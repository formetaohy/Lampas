use lampas_core::binary::{Reader, Writer};

use crate::error::Result;

pub fn put_vec<T>(
    writer: &mut Writer,
    items: &[T],
    encode: impl Fn(&mut Writer, &T) -> Result<()>,
) -> Result<()> {
    writer.count(items.len())?;
    for item in items {
        encode(writer, item)?;
    }
    Ok(())
}

pub fn get_vec<T>(
    reader: &mut Reader<'_>,
    decode: impl Fn(&mut Reader<'_>) -> Result<T>,
) -> Result<Vec<T>> {
    let count = reader.count()?;
    let mut items = Vec::with_capacity(count.min(1 << 20));
    for _ in 0..count {
        items.push(decode(reader)?);
    }
    Ok(items)
}

pub fn put_strings(writer: &mut Writer, items: &[String]) -> Result<()> {
    writer.count(items.len())?;
    for item in items {
        writer.string(item)?;
    }
    Ok(())
}

pub fn get_strings(reader: &mut Reader<'_>) -> Result<Vec<String>> {
    let count = reader.count()?;
    let mut items = Vec::with_capacity(count.min(1 << 20));
    for _ in 0..count {
        items.push(reader.string()?);
    }
    Ok(items)
}

pub fn put_option_u32(writer: &mut Writer, value: Option<u32>) {
    match value {
        Some(value) => {
            writer.bool(true);
            writer.u32(value);
        }
        None => writer.bool(false),
    }
}

pub fn get_option_u32(reader: &mut Reader<'_>) -> Result<Option<u32>> {
    if reader.bool()? {
        Ok(Some(reader.u32()?))
    } else {
        Ok(None)
    }
}
