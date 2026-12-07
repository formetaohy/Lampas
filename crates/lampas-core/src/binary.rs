use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("payload truncated at offset {offset}: need {needed} bytes, {available} available")]
    Truncated {
        offset: usize,
        needed: usize,
        available: usize,
    },
    #[error("invalid utf-8 payload")]
    Utf8(#[from] std::str::Utf8Error),
    #[error("length {0} does not fit into 32 bits")]
    LengthOverflow(usize),
    #[error("{0} trailing bytes after decoding")]
    Trailing(usize),
    #[error("invalid {kind} discriminant {value}")]
    Discriminant { kind: &'static str, value: u32 },
    #[error("integer {value} does not fit into {target}")]
    IntegerRange { value: u64, target: &'static str },
}

pub type Result<T> = std::result::Result<T, Error>;

pub trait PayloadSink {
    fn bytes(&mut self, value: &[u8]);

    fn u8(&mut self, value: u8) {
        self.bytes(&[value]);
    }

    fn u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }
}

impl PayloadSink for Vec<u8> {
    fn bytes(&mut self, value: &[u8]) {
        self.extend_from_slice(value);
    }
}

impl PayloadSink for Writer {
    fn bytes(&mut self, value: &[u8]) {
        Writer::bytes(self, value);
    }
}

#[derive(Default, Clone)]
pub struct Writer {
    buffer: Vec<u8>,
}

impl Writer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buffer: Vec::with_capacity(capacity),
        }
    }

    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.buffer
    }

    pub fn patch_u32(&mut self, position: usize, value: u32) -> Result<()> {
        let end = position
            .checked_add(4)
            .ok_or(Error::LengthOverflow(position))?;
        let target = self
            .buffer
            .get_mut(position..end)
            .ok_or(Error::LengthOverflow(position))?;
        target.copy_from_slice(&value.to_le_bytes());
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    pub fn finish(self) -> Vec<u8> {
        self.buffer
    }

    pub fn u8(&mut self, value: u8) {
        self.buffer.push(value);
    }

    pub fn bool(&mut self, value: bool) {
        self.u8(u8::from(value));
    }

    pub fn u16(&mut self, value: u16) {
        self.buffer.extend_from_slice(&value.to_le_bytes());
    }

    pub fn u32(&mut self, value: u32) {
        self.buffer.extend_from_slice(&value.to_le_bytes());
    }

    pub fn u64(&mut self, value: u64) {
        self.buffer.extend_from_slice(&value.to_le_bytes());
    }

    pub fn i32(&mut self, value: i32) {
        self.buffer.extend_from_slice(&value.to_le_bytes());
    }

    pub fn f32(&mut self, value: f32) {
        self.buffer.extend_from_slice(&value.to_le_bytes());
    }

    pub fn f64(&mut self, value: f64) {
        self.buffer.extend_from_slice(&value.to_le_bytes());
    }

    pub fn bytes(&mut self, value: &[u8]) {
        self.buffer.extend_from_slice(value);
    }

    pub fn count(&mut self, value: usize) -> Result<()> {
        let value = u32::try_from(value).map_err(|_| Error::LengthOverflow(value))?;
        self.u32(value);
        Ok(())
    }

    pub fn string(&mut self, value: &str) -> Result<()> {
        self.count(value.len())?;
        self.bytes(value.as_bytes());
        Ok(())
    }
}

pub struct Reader<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn remaining(&self) -> usize {
        self.data.len() - self.position
    }

    pub fn finish(self) -> Result<()> {
        if self.remaining() == 0 {
            Ok(())
        } else {
            Err(Error::Trailing(self.remaining()))
        }
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        let end = self.position.checked_add(length).ok_or(Error::Truncated {
            offset: self.position,
            needed: length,
            available: self.remaining(),
        })?;
        let slice = self.data.get(self.position..end).ok_or(Error::Truncated {
            offset: self.position,
            needed: length,
            available: self.remaining(),
        })?;
        self.position = end;
        Ok(slice)
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            value => Err(Error::Discriminant {
                kind: "bool",
                value: u32::from(value),
            }),
        }
    }

    pub fn u16(&mut self) -> Result<u16> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    pub fn u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub fn u64(&mut self) -> Result<u64> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    pub fn i32(&mut self) -> Result<i32> {
        let bytes = self.take(4)?;
        Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    pub fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    pub fn bytes(&mut self) -> Result<Vec<u8>> {
        let length = self.count()?;
        Ok(self.take(length)?.to_vec())
    }

    pub fn slice(&mut self, length: usize) -> Result<&'a [u8]> {
        self.take(length)
    }

    pub fn count(&mut self) -> Result<usize> {
        Ok(self.u32()? as usize)
    }

    pub fn string(&mut self) -> Result<String> {
        let length = self.count()?;
        let bytes = self.take(length)?;
        Ok(std::str::from_utf8(bytes)?.to_owned())
    }

    pub fn usize(&mut self) -> Result<usize> {
        let value = self.u64()?;
        usize::try_from(value).map_err(|_| Error::IntegerRange {
            value,
            target: "usize",
        })
    }
}
