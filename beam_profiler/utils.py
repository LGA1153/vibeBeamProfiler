"""Pixel format classification and buffer-to-numpy conversion utilities.

Pixel format constants follow the GenICam PFNC standard.
Helpers are extracted from MVS OpenCV sample code patterns.
"""

import ctypes
import numpy as np

# ---------------------------------------------------------------------------
# Pixel format constants (subset relevant to beam profiling — monochrome)
# Values from mvs_ref/Python/MvImport/PixelType_header.py
# ---------------------------------------------------------------------------

# Standard monochrome
PIXEL_TYPE_MONO8 = 0x01080001
PIXEL_TYPE_MONO8_SIGNED = 0x01080002
PIXEL_TYPE_MONO10 = 0x01100003
PIXEL_TYPE_MONO10_PACKED = 0x010C0004
PIXEL_TYPE_MONO12 = 0x01100005
PIXEL_TYPE_MONO12_PACKED = 0x010C0006
PIXEL_TYPE_MONO14 = 0x01100025
PIXEL_TYPE_MONO16 = 0x01100007

# MVS 4.7 PixelType_header.py uses the PFNC custom bit for HB codes.
# Frame structures can expose a signed int32 while PixelFormat is unsigned.
HB_MONO_PREFIX = 0x81000000
HB_MONO8 = 0x81080001
HB_MONO10 = 0x81100003
HB_MONO10_PACKED = 0x810C0004
HB_MONO12 = 0x81100005
HB_MONO12_PACKED = 0x810C0006
HB_MONO16 = 0x81100007

# Bayer patterns (for color cameras that may be used)
BAYER_PATTERNS = {
    0x01080009: "GR",
    0x0108000A: "RG",
    0x0108000B: "GB",
    0x0108000C: "BG",
    0x0110000F: "GR",
    0x01100010: "RG",
    0x01100011: "GB",
    0x01100012: "BG",
    0x0110002B: "GR",
    0x0110002C: "RG",
    0x0110002D: "GB",
    0x0110002E: "BG",
}

MONO_FORMATS = {
    PIXEL_TYPE_MONO8,
    PIXEL_TYPE_MONO8_SIGNED,
    PIXEL_TYPE_MONO10,
    PIXEL_TYPE_MONO10_PACKED,
    PIXEL_TYPE_MONO12,
    PIXEL_TYPE_MONO12_PACKED,
    PIXEL_TYPE_MONO14,
    PIXEL_TYPE_MONO16,
}

HB_MONO_FORMATS = {
    HB_MONO8,
    HB_MONO10,
    HB_MONO10_PACKED,
    HB_MONO12,
    HB_MONO12_PACKED,
    HB_MONO16,
}

HB_FORMATS = {
    *HB_MONO_FORMATS,
    # Bayer 8/10/12 and packed 10/12.
    0x81080008, 0x81080009, 0x8108000A, 0x8108000B, 0x81080046,
    0x8110000C, 0x8110000D, 0x8110000E, 0x8110000F,
    0x81100010, 0x81100011, 0x81100012, 0x81100013,
    0x810C0026, 0x810C0027, 0x810C0028, 0x810C0029,
    0x810C002A, 0x810C002B, 0x810C002C, 0x810C002D,
    # YUV422, RGB/BGR and RGBA/BGRA.
    0x8210001F, 0x82100032,
    0x82180014, 0x82180015, 0x82200016, 0x82200017,
    0x82300033, 0x8230004B, 0x82400064, 0x82400051,
}


def is_hb_format(en_pixel_type: int) -> bool:
    """Return True if pixel type requires high-bandwidth decode."""
    return (int(en_pixel_type) & 0xFFFFFFFF) in HB_FORMATS


def is_mono_format(en_pixel_type: int) -> bool:
    """Return True if pixel type is a monochrome (non-HB) format."""
    return en_pixel_type in MONO_FORMATS


def is_hb_mono(en_pixel_type: int) -> bool:
    """Return True if pixel type is an HB-encoded monochrome format."""
    return (int(en_pixel_type) & 0xFFFFFFFF) in HB_MONO_FORMATS


def pixel_bytes_per_pixel(en_pixel_type: int) -> int:
    """Return bytes per pixel for known monochrome formats."""
    mapping = {
        PIXEL_TYPE_MONO8: 1,
        PIXEL_TYPE_MONO8_SIGNED: 1,
        PIXEL_TYPE_MONO10: 2,
        PIXEL_TYPE_MONO10_PACKED: 2,
        PIXEL_TYPE_MONO12: 2,
        PIXEL_TYPE_MONO12_PACKED: 2,
        PIXEL_TYPE_MONO14: 2,
        PIXEL_TYPE_MONO16: 2,
    }
    return mapping.get(en_pixel_type, 1)


def max_for_pixel_format(en_pixel_type: int) -> int:
    """Full scale after HB decode. Color formats are converted to Mono8."""
    en_pixel_type = int(en_pixel_type) & 0xFFFFFFFF
    if en_pixel_type in (
        PIXEL_TYPE_MONO8,
        PIXEL_TYPE_MONO8_SIGNED,
        HB_MONO8,
    ):
        return 255
    if en_pixel_type in (
        PIXEL_TYPE_MONO10,
        PIXEL_TYPE_MONO10_PACKED,
        HB_MONO10,
        HB_MONO10_PACKED,
    ):
        return 1023
    if en_pixel_type in (
        PIXEL_TYPE_MONO12,
        PIXEL_TYPE_MONO12_PACKED,
        HB_MONO12,
        HB_MONO12_PACKED,
    ):
        return 4095
    if en_pixel_type == PIXEL_TYPE_MONO14:
        return 16383
    if en_pixel_type in (PIXEL_TYPE_MONO16, HB_MONO16):
        return 65535
    return 255  # fallback


def buffer_to_numpy(p_buf_addr, width: int, height: int,
                    en_pixel_type: int) -> np.ndarray:
    """Convert an MVS frame buffer pointer to a float32 numpy array (H, W).

    Handles Mono8/10/12/16. For 10/12/14/16 bit, values are preserved as-is
    in float32 (not normalized to [0,1] or [0,255]).

    Args:
        p_buf_addr: ctypes pointer to raw image data.
        width, height: Image dimensions in pixels.
        en_pixel_type: MVS pixel type constant.

    Returns:
        numpy float32 array of shape (height, width).
    """
    if en_pixel_type == PIXEL_TYPE_MONO8 or en_pixel_type == PIXEL_TYPE_MONO8_SIGNED:
        buf = ctypes.cast(p_buf_addr, ctypes.POINTER(ctypes.c_ubyte * (width * height)))
        arr = np.frombuffer(buf.contents, dtype=np.uint8).reshape(height, width)
        return arr.astype(np.float32)

    if en_pixel_type in (PIXEL_TYPE_MONO10, PIXEL_TYPE_MONO12,
                          PIXEL_TYPE_MONO14, PIXEL_TYPE_MONO16):
        buf = ctypes.cast(p_buf_addr, ctypes.POINTER(ctypes.c_uint16 * (width * height)))
        arr = np.frombuffer(buf.contents, dtype=np.uint16).reshape(height, width)
        return arr.astype(np.float32)

    if en_pixel_type in (PIXEL_TYPE_MONO10_PACKED, PIXEL_TYPE_MONO12_PACKED):
        # Legacy GigE Vision Packed (distinct from Mono10p/Mono12p). Bytes
        # 0 and 2 are the high bytes. The middle byte holds pixel 0's low
        # bits at bit 0 and pixel 1's at bit 4, with padding in Mono10Packed.
        if width % 2:
            raise ValueError("Packed monochrome rows require pairs of pixels")
        low_bits = 2 if en_pixel_type == PIXEL_TYPE_MONO10_PACKED else 4
        mask = (1 << low_bits) - 1
        n_bytes = width * height * 3 // 2
        buf = ctypes.cast(p_buf_addr, ctypes.POINTER(ctypes.c_ubyte * n_bytes))
        first, middle, second = np.frombuffer(buf.contents, dtype=np.uint8).reshape(-1, 3).T
        out = np.empty(width * height, dtype=np.uint16)
        out[0::2] = (first.astype(np.uint16) << low_bits) | (middle & mask)
        out[1::2] = (second.astype(np.uint16) << low_bits) | ((middle >> 4) & mask)
        return out.reshape(height, width).astype(np.float32)

    # Fallback: treat as 8-bit
    raw = ctypes.string_at(p_buf_addr, width * height)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width)
    return arr.astype(np.float32)


def max_value_for_bit_depth(bit_depth: int) -> int:
    """Return the maximum pixel value for a given bit depth.

    Examples:
        max_value_for_bit_depth(8)  → 255
        max_value_for_bit_depth(12) → 4095
        max_value_for_bit_depth(16) → 65535
    """
    return (1 << bit_depth) - 1


def bit_depth_to_pixel_name(bit_depth: int) -> str:
    """Return a GenICam-style pixel format name from a bit depth.

    Examples:
        bit_depth_to_pixel_name(8)  → "Mono8"
        bit_depth_to_pixel_name(12) → "Mono12"
        bit_depth_to_pixel_name(16) → "Mono16"
    """
    return f"Mono{bit_depth}"
