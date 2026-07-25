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

# High-bandwidth monochrome (used with HB decode)
HB_MONO_PREFIX = 0x02000000
HB_MONO8 = 0x02080001
HB_MONO10 = 0x02100003
HB_MONO10_PACKED = 0x020C0004
HB_MONO12 = 0x02100005
HB_MONO12_PACKED = 0x020C0006
HB_MONO16 = 0x02100007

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
    0x02080001, 0x02080009, 0x0208000A, 0x0208000B, 0x0208000C,
    0x02080021, 0x02080022, 0x02080023, 0x02080024,
    0x02080029, 0x0208002A, 0x0208002B, 0x0208002C,
    0x02100003, 0x0210000F, 0x02100010, 0x02100011, 0x02100012,
    0x02100025, 0x02100026, 0x02100027, 0x02100028,
    0x0210002D, 0x0210002E, 0x0210002F, 0x02100030,
    0x020C0004, 0x020C000C, 0x020C000D, 0x020C000E, 0x020C000F,
    0x02100005, 0x02100013, 0x02100014, 0x02100015, 0x02100016,
    0x020C0006, 0x020C0010, 0x020C0011, 0x020C0012, 0x020C0013,
    0x02100007, 0x02100017, 0x02100018, 0x02100019, 0x0210001A,
    0x020C0008, 0x020C0014, 0x020C0015, 0x020C0016, 0x020C0017,
    0x02100009, 0x0210001B, 0x0210001C, 0x0210001D, 0x0210001E,
    0x0210002B, 0x0210002C, 0x020C0007,
    0x02100021, 0x02100022, 0x02100023, 0x02100024,
}


def is_hb_format(en_pixel_type: int) -> bool:
    """Return True if pixel type requires high-bandwidth decode."""
    return en_pixel_type in HB_FORMATS


def is_mono_format(en_pixel_type: int) -> bool:
    """Return True if pixel type is a monochrome (non-HB) format."""
    return en_pixel_type in MONO_FORMATS


def is_hb_mono(en_pixel_type: int) -> bool:
    """Return True if pixel type is an HB-encoded monochrome format."""
    return en_pixel_type in HB_MONO_FORMATS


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
    """Return the maximum possible pixel value for a given format.

    Used by auto-exposure to determine the target peak value.
    """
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

    if en_pixel_type == PIXEL_TYPE_MONO10_PACKED:
        # 3 bytes = 2 pixels
        n_bytes = width * height * 3 // 2
        raw = ctypes.string_at(p_buf_addr, n_bytes)
        arr = np.frombuffer(raw, dtype=np.uint8)
        # Unpack: 3 bytes → 2 x 10-bit pixels
        even = (arr[0::3].astype(np.uint16) << 2) | (arr[1::3] >> 6)
        odd = ((arr[1::3].astype(np.uint16) & 0x3F) << 4) | (arr[2::3] >> 4)
        out = np.empty(width * height, dtype=np.uint16)
        out[0::2] = even
        out[1::2] = odd
        return out.reshape(height, width).astype(np.float32)

    if en_pixel_type == PIXEL_TYPE_MONO12_PACKED:
        # 3 bytes = 2 pixels
        n_bytes = width * height * 3 // 2
        raw = ctypes.string_at(p_buf_addr, n_bytes)
        arr = np.frombuffer(raw, dtype=np.uint8)
        even = (arr[0::3].astype(np.uint16) << 4) | (arr[1::3] >> 4)
        odd = ((arr[1::3].astype(np.uint16) & 0x0F) << 8) | arr[2::3]
        out = np.empty(width * height, dtype=np.uint16)
        out[0::2] = even
        out[1::2] = odd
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
