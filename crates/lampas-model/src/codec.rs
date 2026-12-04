use lampas_core::binary::{Reader, Writer};
use lampas_image::ClearValue;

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

pub fn put_bytes(writer: &mut Writer, value: &[u8]) -> Result<()> {
    writer.count(value.len())?;
    writer.bytes(value);
    Ok(())
}

pub fn get_bytes(reader: &mut Reader<'_>) -> Result<Vec<u8>> {
    Ok(reader.bytes()?)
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

pub fn put_option_u64(writer: &mut Writer, value: Option<u64>) {
    match value {
        Some(value) => {
            writer.bool(true);
            writer.u64(value);
        }
        None => writer.bool(false),
    }
}

pub fn get_option_u64(reader: &mut Reader<'_>) -> Result<Option<u64>> {
    if reader.bool()? {
        Ok(Some(reader.u64()?))
    } else {
        Ok(None)
    }
}

pub fn put_clear(writer: &mut Writer, value: ClearValue) {
    match value {
        ClearValue::Float(components) => {
            writer.u8(0);
            for component in components {
                writer.f32(component);
            }
        }
        ClearValue::Uint(components) => {
            writer.u8(1);
            for component in components {
                writer.u32(component);
            }
        }
        ClearValue::Sint(components) => {
            writer.u8(2);
            for component in components {
                writer.i32(component);
            }
        }
        ClearValue::DepthStencil { depth, stencil } => {
            writer.u8(3);
            writer.f32(depth);
            writer.u32(stencil);
        }
    }
}

pub fn get_clear(reader: &mut Reader<'_>) -> Result<ClearValue> {
    Ok(match reader.u8()? {
        0 => ClearValue::Float([reader.f32()?, reader.f32()?, reader.f32()?, reader.f32()?]),
        1 => ClearValue::Uint([reader.u32()?, reader.u32()?, reader.u32()?, reader.u32()?]),
        2 => ClearValue::Sint([reader.i32()?, reader.i32()?, reader.i32()?, reader.i32()?]),
        3 => ClearValue::DepthStencil {
            depth: reader.f32()?,
            stencil: reader.u32()?,
        },
        value => {
            return Err(crate::error::Error::UnknownTag {
                kind: "clear value",
                value: u32::from(value),
            });
        }
    })
}

pub fn put_ints<const N: usize>(writer: &mut Writer, value: &[i32; N]) {
    for item in value {
        writer.i32(*item);
    }
}

pub fn get_ints<const N: usize>(reader: &mut Reader<'_>) -> Result<[i32; N]> {
    let mut value = [0i32; N];
    for item in &mut value {
        *item = reader.i32()?;
    }
    Ok(value)
}

pub fn put_uints<const N: usize>(writer: &mut Writer, value: &[u32; N]) {
    for item in value {
        writer.u32(*item);
    }
}

pub fn get_uints<const N: usize>(reader: &mut Reader<'_>) -> Result<[u32; N]> {
    let mut value = [0u32; N];
    for item in &mut value {
        *item = reader.u32()?;
    }
    Ok(value)
}
