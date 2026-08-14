#!/usr/bin/env python3
"""Generate simple PNG icons (16/48/128 px) for the extension.

Uses Pillow if available. If Pillow is not installed, it writes valid
minimal PNGs using only the standard library (zlib + struct) so the
manifest icons always load.

Run:  python extension/make_icons.py
"""

from __future__ import annotations

import os
import struct
import zlib

ICON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons")
SIZES = [16, 48, 128]

# Brand colour (Gmail-ish blue) and accent.
BG = (26, 115, 232)      # blue
FG = (255, 255, 255)     # white


def _try_pillow() -> bool:
    try:
        from PIL import Image, ImageDraw  # noqa: F401
    except Exception:
        return False

    from PIL import Image, ImageDraw

    for size in SIZES:
        img = Image.new("RGBA", (size, size), BG + (255,))
        draw = ImageDraw.Draw(img)
        # Draw a simple envelope: rectangle + triangle flap.
        m = max(2, size // 6)
        draw.rectangle([m, m + size // 8, size - m, size - m], outline=FG, width=max(1, size // 20))
        draw.line([m, m + size // 8, size / 2, size / 2], fill=FG, width=max(1, size // 20))
        draw.line([size - m, m + size // 8, size / 2, size / 2], fill=FG, width=max(1, size // 20))
        img.save(os.path.join(ICON_DIR, f"icon{size}.png"))
    return True


def _write_solid_png(path: str, size: int, rgb: tuple[int, int, int]) -> None:
    """Write a solid-colour PNG using only the stdlib (no Pillow needed)."""
    width = height = size
    r, g, b = rgb
    # Each row: filter byte (0) + RGB pixels.
    row = bytes([0]) + bytes([r, g, b]) * width
    raw = row * height
    compressed = zlib.compress(raw, 9)

    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit, colour type 2 (RGB)
    png = sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def main() -> None:
    os.makedirs(ICON_DIR, exist_ok=True)
    if _try_pillow():
        print(f"Generated envelope icons with Pillow in {ICON_DIR}")
        return
    for size in SIZES:
        _write_solid_png(os.path.join(ICON_DIR, f"icon{size}.png"), size, BG)
    print(f"Pillow not found; wrote solid-colour fallback PNGs in {ICON_DIR}")


if __name__ == "__main__":
    main()
