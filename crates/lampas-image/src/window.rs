use crate::pixel::{AspectLayout, ImageAspect};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TexelWindow {
    pub aspect: ImageAspect,
    pub pixel: [u32; 2],
    pub element: [u32; 2],
    pub element_bytes: u32,
    pub offset: [u32; 3],
    pub extent: [u32; 3],
    pub local: [u32; 2],
}

impl AspectLayout {
    pub fn texel_window(
        self,
        aspect: ImageAspect,
        pixel_extent: [u32; 3],
        x: u32,
        y: u32,
    ) -> Option<TexelWindow> {
        let columns = self.subsample_width.max(1);
        let rows = self.subsample_height.max(1);
        let element = [x / columns, y / rows];
        let blocked = self.plane.is_none() && (columns > 1 || rows > 1);
        if blocked {
            let extent = [
                columns.min(pixel_extent[0].saturating_sub(element[0] * columns)),
                rows.min(pixel_extent[1].saturating_sub(element[1] * rows)),
                1,
            ];
            if extent[0] == 0 || extent[1] == 0 {
                return None;
            }
            return Some(TexelWindow {
                aspect,
                pixel: [x, y],
                element,
                element_bytes: self.element_bytes,
                offset: [element[0] * columns, element[1] * rows, 0],
                extent,
                local: [x - element[0] * columns, y - element[1] * rows],
            });
        }
        let element_extent = self.extent(pixel_extent);
        if element[0] >= element_extent[0] || element[1] >= element_extent[1] {
            return None;
        }
        Some(TexelWindow {
            aspect,
            pixel: [x, y],
            element,
            element_bytes: self.element_bytes,
            offset: [element[0], element[1], 0],
            extent: [1, 1, 1],
            local: [0, 0],
        })
    }
}

impl TexelWindow {
    pub const fn bytes(self) -> u64 {
        self.element_bytes as u64
    }

    pub const fn is_plane(self) -> bool {
        matches!(
            self.aspect,
            ImageAspect::Plane0 | ImageAspect::Plane1 | ImageAspect::Plane2
        )
    }

    pub fn is_block(self) -> bool {
        self.local != [0, 0] || self.extent[0] > 1 || self.extent[1] > 1
    }

    pub const fn request_point(self) -> [u32; 2] {
        match self.is_plane() {
            true => self.element,
            false => self.pixel,
        }
    }

    pub fn layer_offset(self, row_pitch: u32) -> Option<u64> {
        u64::from(self.element[1])
            .checked_mul(u64::from(row_pitch))?
            .checked_add(u64::from(self.element[0]).checked_mul(self.bytes())?)
    }

    pub fn covers(self, offset: [i32; 3], extent: [u32; 3]) -> bool {
        if extent[0] == 0 || extent[1] == 0 {
            return false;
        }
        let [x, y] = self.request_point();
        let left = i64::from(offset[0]);
        let top = i64::from(offset[1]);
        let x = i64::from(x);
        let y = i64::from(y);
        x >= left && x < left + i64::from(extent[0]) && y >= top && y < top + i64::from(extent[1])
    }
}
