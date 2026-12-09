use crate::format::PixelFormat;

const DXGI_FORMAT_R32G32B32A32_TYPELESS: u32 = 1;
const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
const DXGI_FORMAT_R32G32B32A32_SINT: u32 = 4;
const DXGI_FORMAT_R32G32B32_TYPELESS: u32 = 5;
const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
const DXGI_FORMAT_R32G32B32_UINT: u32 = 7;
const DXGI_FORMAT_R32G32B32_SINT: u32 = 8;
const DXGI_FORMAT_R16G16B16A16_TYPELESS: u32 = 9;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R16G16B16A16_UNORM: u32 = 11;
const DXGI_FORMAT_R16G16B16A16_UINT: u32 = 12;
const DXGI_FORMAT_R16G16B16A16_SNORM: u32 = 13;
const DXGI_FORMAT_R16G16B16A16_SINT: u32 = 14;
const DXGI_FORMAT_R32G32_TYPELESS: u32 = 15;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R32G32_UINT: u32 = 17;
const DXGI_FORMAT_R32G32_SINT: u32 = 18;
const DXGI_FORMAT_R32G8X24_TYPELESS: u32 = 19;
const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
const DXGI_FORMAT_R10G10B10A2_TYPELESS: u32 = 23;
const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R10G10B10A2_UINT: u32 = 25;
const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
const DXGI_FORMAT_R8G8B8A8_TYPELESS: u32 = 27;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
const DXGI_FORMAT_R8G8B8A8_UINT: u32 = 30;
const DXGI_FORMAT_R8G8B8A8_SNORM: u32 = 31;
const DXGI_FORMAT_R8G8B8A8_SINT: u32 = 32;
const DXGI_FORMAT_R16G16_TYPELESS: u32 = 33;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_R16G16_UNORM: u32 = 35;
const DXGI_FORMAT_R16G16_UINT: u32 = 36;
const DXGI_FORMAT_R16G16_SNORM: u32 = 37;
const DXGI_FORMAT_R16G16_SINT: u32 = 38;
const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
const DXGI_FORMAT_D32_FLOAT: u32 = 40;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R32_SINT: u32 = 43;
const DXGI_FORMAT_R24G8_TYPELESS: u32 = 44;
const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
const DXGI_FORMAT_R24_UNORM_X8_TYPELESS: u32 = 46;
const DXGI_FORMAT_R8G8_TYPELESS: u32 = 48;
const DXGI_FORMAT_R8G8_UNORM: u32 = 49;
const DXGI_FORMAT_R8G8_UINT: u32 = 50;
const DXGI_FORMAT_R8G8_SNORM: u32 = 51;
const DXGI_FORMAT_R8G8_SINT: u32 = 52;
const DXGI_FORMAT_R16_TYPELESS: u32 = 53;
const DXGI_FORMAT_R16_FLOAT: u32 = 54;
const DXGI_FORMAT_D16_UNORM: u32 = 55;
const DXGI_FORMAT_R16_UNORM: u32 = 56;
const DXGI_FORMAT_R16_UINT: u32 = 57;
const DXGI_FORMAT_R16_SNORM: u32 = 58;
const DXGI_FORMAT_R16_SINT: u32 = 59;
const DXGI_FORMAT_R8_TYPELESS: u32 = 60;
const DXGI_FORMAT_R8_UNORM: u32 = 61;
const DXGI_FORMAT_R8_UINT: u32 = 62;
const DXGI_FORMAT_R8_SNORM: u32 = 63;
const DXGI_FORMAT_R8_SINT: u32 = 64;
const DXGI_FORMAT_A8_UNORM: u32 = 65;
const DXGI_FORMAT_R9G9B9E5_SHAREDEXP: u32 = 67;
const DXGI_FORMAT_R8G8_B8G8_UNORM: u32 = 68;
const DXGI_FORMAT_G8R8_G8B8_UNORM: u32 = 69;
const DXGI_FORMAT_BC1_TYPELESS: u32 = 70;
const DXGI_FORMAT_BC1_UNORM: u32 = 71;
const DXGI_FORMAT_BC1_UNORM_SRGB: u32 = 72;
const DXGI_FORMAT_BC2_TYPELESS: u32 = 73;
const DXGI_FORMAT_BC2_UNORM: u32 = 74;
const DXGI_FORMAT_BC2_UNORM_SRGB: u32 = 75;
const DXGI_FORMAT_BC3_TYPELESS: u32 = 76;
const DXGI_FORMAT_BC3_UNORM: u32 = 77;
const DXGI_FORMAT_BC3_UNORM_SRGB: u32 = 78;
const DXGI_FORMAT_BC4_TYPELESS: u32 = 79;
const DXGI_FORMAT_BC4_UNORM: u32 = 80;
const DXGI_FORMAT_BC4_SNORM: u32 = 81;
const DXGI_FORMAT_BC5_TYPELESS: u32 = 82;
const DXGI_FORMAT_BC5_UNORM: u32 = 83;
const DXGI_FORMAT_BC5_SNORM: u32 = 84;
const DXGI_FORMAT_B5G6R5_UNORM: u32 = 85;
const DXGI_FORMAT_B5G5R5A1_UNORM: u32 = 86;
const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
const DXGI_FORMAT_B8G8R8A8_TYPELESS: u32 = 90;
const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: u32 = 91;
const DXGI_FORMAT_BC6H_TYPELESS: u32 = 94;
const DXGI_FORMAT_BC6H_UF16: u32 = 95;
const DXGI_FORMAT_BC6H_SF16: u32 = 96;
const DXGI_FORMAT_BC7_TYPELESS: u32 = 97;
const DXGI_FORMAT_BC7_UNORM: u32 = 98;
const DXGI_FORMAT_BC7_UNORM_SRGB: u32 = 99;
const DXGI_FORMAT_NV12: u32 = 103;
const DXGI_FORMAT_P010: u32 = 104;
const DXGI_FORMAT_P016: u32 = 105;
const DXGI_FORMAT_YUY2: u32 = 107;
const DXGI_FORMAT_Y210: u32 = 108;
const DXGI_FORMAT_Y216: u32 = 109;
const DXGI_FORMAT_B4G4R4A4_UNORM: u32 = 115;
const DXGI_FORMAT_A4B4G4R4_UNORM: u32 = 191;

#[derive(Clone, Copy)]
struct DxgiEntry {
    code: u32,
    format: PixelFormat,
    typed: bool,
}

const fn entry(code: u32, format: PixelFormat) -> DxgiEntry {
    DxgiEntry {
        code,
        format,
        typed: true,
    }
}

const fn typeless_entry(code: u32, format: PixelFormat) -> DxgiEntry {
    DxgiEntry {
        code,
        format,
        typed: false,
    }
}

use PixelFormat::{
    A1R5G5B5UnormPack16, A2B10G10R10UintPack32, A2B10G10R10UnormPack32, A4B4G4R4UnormPack16,
    A4R4G4B4UnormPack16, A8UnormKhr, B8G8R8A8Srgb, B8G8R8A8Unorm, B8G8R8G8422Unorm,
    B10G11R11UfloatPack32, BC1RgbaSrgbBlock, BC1RgbaUnormBlock, BC2SrgbBlock, BC2UnormBlock,
    BC3SrgbBlock, BC3UnormBlock, BC4SnormBlock, BC4UnormBlock, BC5SnormBlock, BC5UnormBlock,
    BC6HSfloatBlock, BC6HUfloatBlock, BC7SrgbBlock, BC7UnormBlock, D16Unorm, D24UnormS8Uint,
    D32Sfloat, D32SfloatS8Uint, E5B9G9R9UfloatPack32, G8B8G8R8422Unorm, G8B8R82Plane420Unorm,
    G10X6B10X6G10X6R10X6422Unorm4Pack16, G10X6B10X6R10X62Plane420Unorm3Pack16,
    G16B16G16R16422Unorm, G16B16R162Plane420Unorm, R5G6B5UnormPack16, R8G8B8A8Sint, R8G8B8A8Snorm,
    R8G8B8A8Srgb, R8G8B8A8Uint, R8G8B8A8Unorm, R8G8Sint, R8G8Snorm, R8G8Uint, R8G8Unorm, R8Sint,
    R8Snorm, R8Uint, R8Unorm, R16G16B16A16Sfloat, R16G16B16A16Sint, R16G16B16A16Snorm,
    R16G16B16A16Uint, R16G16B16A16Unorm, R16G16Sfloat, R16G16Sint, R16G16Snorm, R16G16Uint,
    R16G16Unorm, R16Sfloat, R16Sint, R16Snorm, R16Uint, R16Unorm, R32G32B32A32Sfloat,
    R32G32B32A32Sint, R32G32B32A32Uint, R32G32B32Sfloat, R32G32B32Sint, R32G32B32Uint,
    R32G32Sfloat, R32G32Sint, R32G32Uint, R32Sfloat, R32Sint, R32Uint, X8D24UnormPack32,
};

const DXGI_FORMATS: &[DxgiEntry] = &[
    typeless_entry(DXGI_FORMAT_R32G32B32A32_TYPELESS, R32G32B32A32Sfloat),
    entry(DXGI_FORMAT_R32G32B32A32_FLOAT, R32G32B32A32Sfloat),
    entry(DXGI_FORMAT_R32G32B32A32_UINT, R32G32B32A32Uint),
    entry(DXGI_FORMAT_R32G32B32A32_SINT, R32G32B32A32Sint),
    typeless_entry(DXGI_FORMAT_R32G32B32_TYPELESS, R32G32B32Sfloat),
    entry(DXGI_FORMAT_R32G32B32_FLOAT, R32G32B32Sfloat),
    entry(DXGI_FORMAT_R32G32B32_UINT, R32G32B32Uint),
    entry(DXGI_FORMAT_R32G32B32_SINT, R32G32B32Sint),
    typeless_entry(DXGI_FORMAT_R16G16B16A16_TYPELESS, R16G16B16A16Sfloat),
    entry(DXGI_FORMAT_R16G16B16A16_FLOAT, R16G16B16A16Sfloat),
    entry(DXGI_FORMAT_R16G16B16A16_UNORM, R16G16B16A16Unorm),
    entry(DXGI_FORMAT_R16G16B16A16_UINT, R16G16B16A16Uint),
    entry(DXGI_FORMAT_R16G16B16A16_SNORM, R16G16B16A16Snorm),
    entry(DXGI_FORMAT_R16G16B16A16_SINT, R16G16B16A16Sint),
    typeless_entry(DXGI_FORMAT_R32G32_TYPELESS, R32G32Sfloat),
    entry(DXGI_FORMAT_R32G32_FLOAT, R32G32Sfloat),
    entry(DXGI_FORMAT_R32G32_UINT, R32G32Uint),
    entry(DXGI_FORMAT_R32G32_SINT, R32G32Sint),
    typeless_entry(DXGI_FORMAT_R32G8X24_TYPELESS, D32SfloatS8Uint),
    entry(DXGI_FORMAT_D32_FLOAT_S8X24_UINT, D32SfloatS8Uint),
    typeless_entry(DXGI_FORMAT_R10G10B10A2_TYPELESS, A2B10G10R10UnormPack32),
    entry(DXGI_FORMAT_R10G10B10A2_UNORM, A2B10G10R10UnormPack32),
    entry(DXGI_FORMAT_R10G10B10A2_UINT, A2B10G10R10UintPack32),
    entry(DXGI_FORMAT_R11G11B10_FLOAT, B10G11R11UfloatPack32),
    typeless_entry(DXGI_FORMAT_R8G8B8A8_TYPELESS, R8G8B8A8Unorm),
    entry(DXGI_FORMAT_R8G8B8A8_UNORM, R8G8B8A8Unorm),
    entry(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, R8G8B8A8Srgb),
    entry(DXGI_FORMAT_R8G8B8A8_UINT, R8G8B8A8Uint),
    entry(DXGI_FORMAT_R8G8B8A8_SNORM, R8G8B8A8Snorm),
    entry(DXGI_FORMAT_R8G8B8A8_SINT, R8G8B8A8Sint),
    typeless_entry(DXGI_FORMAT_R16G16_TYPELESS, R16G16Sfloat),
    entry(DXGI_FORMAT_R16G16_FLOAT, R16G16Sfloat),
    entry(DXGI_FORMAT_R16G16_UNORM, R16G16Unorm),
    entry(DXGI_FORMAT_R16G16_UINT, R16G16Uint),
    entry(DXGI_FORMAT_R16G16_SNORM, R16G16Snorm),
    entry(DXGI_FORMAT_R16G16_SINT, R16G16Sint),
    typeless_entry(DXGI_FORMAT_R32_TYPELESS, R32Sfloat),
    entry(DXGI_FORMAT_D32_FLOAT, D32Sfloat),
    entry(DXGI_FORMAT_R32_FLOAT, R32Sfloat),
    entry(DXGI_FORMAT_R32_UINT, R32Uint),
    entry(DXGI_FORMAT_R32_SINT, R32Sint),
    typeless_entry(DXGI_FORMAT_R24G8_TYPELESS, D24UnormS8Uint),
    entry(DXGI_FORMAT_D24_UNORM_S8_UINT, D24UnormS8Uint),
    entry(DXGI_FORMAT_R24_UNORM_X8_TYPELESS, X8D24UnormPack32),
    typeless_entry(DXGI_FORMAT_R8G8_TYPELESS, R8G8Unorm),
    entry(DXGI_FORMAT_R8G8_UNORM, R8G8Unorm),
    entry(DXGI_FORMAT_R8G8_UINT, R8G8Uint),
    entry(DXGI_FORMAT_R8G8_SNORM, R8G8Snorm),
    entry(DXGI_FORMAT_R8G8_SINT, R8G8Sint),
    typeless_entry(DXGI_FORMAT_R16_TYPELESS, R16Sfloat),
    entry(DXGI_FORMAT_R16_FLOAT, R16Sfloat),
    entry(DXGI_FORMAT_D16_UNORM, D16Unorm),
    entry(DXGI_FORMAT_R16_UNORM, R16Unorm),
    entry(DXGI_FORMAT_R16_UINT, R16Uint),
    entry(DXGI_FORMAT_R16_SNORM, R16Snorm),
    entry(DXGI_FORMAT_R16_SINT, R16Sint),
    typeless_entry(DXGI_FORMAT_R8_TYPELESS, R8Unorm),
    entry(DXGI_FORMAT_R8_UNORM, R8Unorm),
    entry(DXGI_FORMAT_R8_UINT, R8Uint),
    entry(DXGI_FORMAT_R8_SNORM, R8Snorm),
    entry(DXGI_FORMAT_R8_SINT, R8Sint),
    entry(DXGI_FORMAT_A8_UNORM, A8UnormKhr),
    entry(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, E5B9G9R9UfloatPack32),
    entry(DXGI_FORMAT_R8G8_B8G8_UNORM, B8G8R8G8422Unorm),
    entry(DXGI_FORMAT_G8R8_G8B8_UNORM, G8B8G8R8422Unorm),
    typeless_entry(DXGI_FORMAT_BC1_TYPELESS, BC1RgbaUnormBlock),
    entry(DXGI_FORMAT_BC1_UNORM, BC1RgbaUnormBlock),
    entry(DXGI_FORMAT_BC1_UNORM_SRGB, BC1RgbaSrgbBlock),
    typeless_entry(DXGI_FORMAT_BC2_TYPELESS, BC2UnormBlock),
    entry(DXGI_FORMAT_BC2_UNORM, BC2UnormBlock),
    entry(DXGI_FORMAT_BC2_UNORM_SRGB, BC2SrgbBlock),
    typeless_entry(DXGI_FORMAT_BC3_TYPELESS, BC3UnormBlock),
    entry(DXGI_FORMAT_BC3_UNORM, BC3UnormBlock),
    entry(DXGI_FORMAT_BC3_UNORM_SRGB, BC3SrgbBlock),
    typeless_entry(DXGI_FORMAT_BC4_TYPELESS, BC4UnormBlock),
    entry(DXGI_FORMAT_BC4_UNORM, BC4UnormBlock),
    entry(DXGI_FORMAT_BC4_SNORM, BC4SnormBlock),
    typeless_entry(DXGI_FORMAT_BC5_TYPELESS, BC5UnormBlock),
    entry(DXGI_FORMAT_BC5_UNORM, BC5UnormBlock),
    entry(DXGI_FORMAT_BC5_SNORM, BC5SnormBlock),
    entry(DXGI_FORMAT_B5G6R5_UNORM, R5G6B5UnormPack16),
    entry(DXGI_FORMAT_B5G5R5A1_UNORM, A1R5G5B5UnormPack16),
    entry(DXGI_FORMAT_B8G8R8A8_UNORM, B8G8R8A8Unorm),
    typeless_entry(DXGI_FORMAT_B8G8R8A8_TYPELESS, B8G8R8A8Unorm),
    entry(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, B8G8R8A8Srgb),
    typeless_entry(DXGI_FORMAT_BC6H_TYPELESS, BC6HUfloatBlock),
    entry(DXGI_FORMAT_BC6H_UF16, BC6HUfloatBlock),
    entry(DXGI_FORMAT_BC6H_SF16, BC6HSfloatBlock),
    typeless_entry(DXGI_FORMAT_BC7_TYPELESS, BC7UnormBlock),
    entry(DXGI_FORMAT_BC7_UNORM, BC7UnormBlock),
    entry(DXGI_FORMAT_BC7_UNORM_SRGB, BC7SrgbBlock),
    entry(DXGI_FORMAT_NV12, G8B8R82Plane420Unorm),
    entry(DXGI_FORMAT_P010, G10X6B10X6R10X62Plane420Unorm3Pack16),
    entry(DXGI_FORMAT_P016, G16B16R162Plane420Unorm),
    entry(DXGI_FORMAT_YUY2, G8B8G8R8422Unorm),
    entry(DXGI_FORMAT_Y210, G10X6B10X6G10X6R10X6422Unorm4Pack16),
    entry(DXGI_FORMAT_Y216, G16B16G16R16422Unorm),
    entry(DXGI_FORMAT_B4G4R4A4_UNORM, A4R4G4B4UnormPack16),
    entry(DXGI_FORMAT_A4B4G4R4_UNORM, A4B4G4R4UnormPack16),
];

const _: () = {
    let mut index = 1;
    while index < DXGI_FORMATS.len() {
        if DXGI_FORMATS[index - 1].code >= DXGI_FORMATS[index].code {
            panic!("dxgi format table is not sorted by code");
        }
        index += 1;
    }
    let mut typeless_index = 0;
    while typeless_index < DXGI_FORMATS.len() {
        if !DXGI_FORMATS[typeless_index].typed {
            let format = DXGI_FORMATS[typeless_index].format as u32;
            let mut found = false;
            let mut scan = 0;
            while scan < DXGI_FORMATS.len() {
                if DXGI_FORMATS[scan].typed && DXGI_FORMATS[scan].format as u32 == format {
                    found = true;
                }
                scan += 1;
            }
            if !found {
                panic!("typeless dxgi entries resolve to a typed bitstream format");
            }
        }
        typeless_index += 1;
    }
};

impl PixelFormat {
    pub fn from_dxgi_code(code: u32) -> Option<Self> {
        DXGI_FORMATS
            .binary_search_by_key(&code, |entry| entry.code)
            .ok()
            .map(|index| DXGI_FORMATS[index].format)
    }

    pub fn dxgi_code(self) -> Option<u32> {
        DXGI_FORMATS
            .iter()
            .find(|entry| entry.typed && entry.format as u32 == self as u32)
            .map(|entry| entry.code)
    }
}
