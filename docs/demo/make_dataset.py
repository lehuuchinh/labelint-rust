"""Build the small YOLO dataset used for docs/demo.svg.

Usage: python make_dataset.py OUT_DIR

The dataset has a few typical problems planted in it (see PLANTED below).
Only the Python standard library is used.
"""
import os
import random
import shutil
import struct
import sys
import zlib

W, H = 320, 240


def write_png(path, pixels):
    rows = b"".join(b"\x00" + bytes(row) for row in pixels)

    def chunk(kind, data):
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(rows, 9))
    png += chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


def scene(seed):
    """A gradient background with a few flat rectangles, different per seed."""
    rng = random.Random(seed)
    top = [rng.randrange(256) for _ in range(3)]
    bottom = [rng.randrange(256) for _ in range(3)]
    rects = []
    for _ in range(rng.randrange(3, 7)):
        x0, y0 = rng.randrange(W - 40), rng.randrange(H - 40)
        rects.append((x0, y0, x0 + rng.randrange(20, 120), y0 + rng.randrange(20, 100),
                      [rng.randrange(256) for _ in range(3)]))
    pixels = []
    for y in range(H):
        t = y / (H - 1)
        base = [int(a + (b - a) * t) for a, b in zip(top, bottom)]
        row = []
        for x in range(W):
            color = base
            for x0, y0, x1, y1, c in rects:
                if x0 <= x < x1 and y0 <= y < y1:
                    color = c
            row += color
        pixels.append(row)
    return pixels


def text(root, rel, content):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n") as f:
        f.write(content)


GOOD = "0 0.30 0.45 0.20 0.50\n1 0.30 0.22 0.08 0.10\n"

PLANTED = {
    # value above 1.0: Ultralytics drops the whole image
    "labels/train/frame_003.txt": "0 0.30 0.45 0.20 0.50\n1 0.30 0.22 1.08 0.10\n",
    # the same box twice
    "labels/train/frame_004.txt": "0 0.30 0.45 0.20 0.50\n0 0.30 0.45 0.20 0.50\n1 0.30 0.22 0.08 0.10\n",
    # class 3 does not exist (only 0 and 1)
    "labels/train/frame_005.txt": "0 0.30 0.45 0.20 0.50\n3 0.30 0.22 0.08 0.10\n",
    # box sticks out of the right edge
    "labels/train/frame_006.txt": "0 0.95 0.50 0.20 0.40\n",
    # label without an image
    "labels/val/frame_011.txt": "0 0.50 0.50 0.20 0.50\n",
}


def main(root):
    shutil.rmtree(root, ignore_errors=True)
    text(root, "data.yaml", "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: person\n  1: helmet\n")
    for i in range(1, 7):
        write_png(os.path.join(root, f"images/train/frame_{i:03d}.png"), scene(i))
        text(root, f"labels/train/frame_{i:03d}.txt", GOOD)
    for i in range(7, 10):
        write_png(os.path.join(root, f"images/val/frame_{i:03d}.png"), scene(i))
        text(root, f"labels/val/frame_{i:03d}.txt", GOOD)
    # a training image copied into val: train/val leakage
    shutil.copy(os.path.join(root, "images/train/frame_002.png"),
                os.path.join(root, "images/val/frame_010.png"))
    text(root, "labels/val/frame_010.txt", GOOD)
    for rel, content in PLANTED.items():
        text(root, rel, content)


if __name__ == "__main__":
    main(sys.argv[1])
