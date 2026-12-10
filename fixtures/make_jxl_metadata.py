"""Writes libjxl_brob.jxl (EXIF and XMP in Brotli-compressed `brob` boxes) and libjxl_cmyk.jxl (CMYK with an embedded
profile). Needs imagecodecs, whose bundled libjxl is driven directly. Run from this folder."""

import ctypes as C
import glob
import math
import os
import struct

import imagecodecs

L = C.CDLL(glob.glob(os.path.dirname(imagecodecs.__file__) + "/.dylibs/libjxl.0*")[0])
for f in ["JxlEncoderCreate", "JxlEncoderFrameSettingsCreate"]:
    getattr(L, f).restype = C.c_void_p


class PF(C.Structure): _fields_ = [("n", C.c_uint32), ("type", C.c_int), ("endian", C.c_int), ("align", C.c_size_t)]


def check(r, what):
    if r:
        raise RuntimeError(f"{what} {r}")


def start(width, height, extra=0):
    enc = C.c_void_p(L.JxlEncoderCreate(None))
    info = (C.c_uint32 * 64)()
    L.JxlEncoderInitBasicInfo(info)
    info[1], info[2], info[3], info[9], info[13], info[14] = width, height, 8, 1, 3, extra
    check(L.JxlEncoderSetBasicInfo(enc, info), "info")
    return enc


def frame(enc, pixels):
    fs = C.c_void_p(L.JxlEncoderFrameSettingsCreate(enc, None))
    L.JxlEncoderSetFrameLossless(fs, 1)
    buf = (C.c_ubyte * len(pixels)).from_buffer(pixels)
    check(L.JxlEncoderAddImageFrame(fs, C.byref(PF(3, 2, 0, 0)), buf, C.c_size_t(len(pixels))), "frame")
    return fs


def finish(enc):
    L.JxlEncoderCloseInput(enc)
    out, buf = bytearray(), (C.c_ubyte * 65536)()
    while True:
        nxt, avail = C.c_void_p(C.addressof(buf)), C.c_size_t(65536)
        r = L.JxlEncoderProcessOutput(enc, C.byref(nxt), C.byref(avail))
        out += bytes(buf[: 65536 - avail.value])
        if r == 0:
            return bytes(out)


# Metadata in `brob` boxes: an EXIF block with one Software tag, and a small XMP packet.
# The picture is 8 by 8, (x * 30 + y * 3 + c * 50) mod 256.
tiff = b"II*\0" + (8).to_bytes(4, "little") + (1).to_bytes(2, "little")
tiff += (0x131).to_bytes(2, "little") + (2).to_bytes(2, "little") + (10).to_bytes(4, "little") + (26).to_bytes(4, "little")
tiff += bytes(4) + b"brob test\0"
xmp = (b'<?xml version="1.0"?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
       b'<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Brotli compressed metadata</dc:title>'
       b'<dc:creator>the quick brown fox</dc:creator></rdf:Description></rdf:RDF></x:xmpmeta>')
enc = start(8, 8)
check(L.JxlEncoderUseContainer(enc, 1), "container")
check(L.JxlEncoderUseBoxes(enc), "boxes")
col = (C.c_ubyte * 256)()
L.JxlColorEncodingSetToSRGB(col, 0)
check(L.JxlEncoderSetColorEncoding(enc, col), "colour")
frame(enc, bytearray((x * 30 + y * 3 + c * 50) & 255 for y in range(8) for x in range(8) for c in range(3)))
for kind, body in ((b"Exif", bytes(4) + tiff), (b"xml ", xmp)):
    check(L.JxlEncoderAddBox(enc, kind, (C.c_ubyte * len(body)).from_buffer_copy(body), C.c_size_t(len(body)), 1), "box")
open("libjxl_brob.jxl", "wb").write(finish(enc))


# A CMYK profile of our own, so that no one else's needs to be shipped: a version 2 table (`mft1`) of 5 by 5 by 5 by 5
# nodes that turns ink into the colour of paint on white paper, as Lab.
def lab_of(c, m, y, k):
    rgb = [(1 - v) * (1 - k) for v in (c, m, y)]
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
    d50 = [[0.4360747, 0.3850649, 0.1430804], [0.2225045, 0.7168786, 0.0606169], [0.0139322, 0.0971045, 0.7141733]]
    x, yy, z = (sum(row[i] * linear[i] for i in range(3)) for row in d50)
    f = lambda t: t ** (1 / 3) if t > (6 / 29) ** 3 else t / (3 * (6 / 29) ** 2) + 4 / 29
    fx, fy, fz = f(x / 0.9642), f(yy), f(z / 0.8249)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


grid = 5
clut = bytearray()
for c in range(grid):
    for m in range(grid):
        for y in range(grid):
            for k in range(grid):
                l, a, b = lab_of(*(v / (grid - 1) for v in (c, m, y, k)))
                clut += bytes([round(l * 255 / 100), round(a + 128), round(b + 128)])
fixed = lambda v: struct.pack(">i", round(v * 65536))
identity = bytes(range(256))
lut = b"mft1" + bytes(4) + bytes([4, 3, grid, 0]) + b"".join(fixed(v) for v in (1, 0, 0, 0, 1, 0, 0, 0, 1))
lut += identity * 4 + bytes(clut) + identity * 3
text = lambda s: b"text\0\0\0\0" + s + b"\0"
tags = [(b"cprt", text(b"CC0")), (b"wtpt", b"XYZ \0\0\0\0" + b"".join(fixed(v) for v in (0.9642, 1.0, 0.8249))), (b"A2B0", lut)]
table, body, at = struct.pack(">I", len(tags)), b"", 128 + 4 + 12 * len(tags)
for name, data in tags:
    table += name + struct.pack(">II", at + len(body), len(data))
    body += data + bytes(-len(data) % 4)
head = bytearray(128)
head[8:12] = bytes([2, 0x20, 0, 0])
head[12:24] = b"prtrCMYKLab "
head[36:40] = b"acsp"
head[68:80] = b"".join(fixed(v) for v in (0.9642, 1.0, 0.8249))
profile = bytes(head) + table + body
profile = struct.pack(">I", len(profile)) + profile[4:]

# 24 by 24: cyan from left to right, magenta from top to bottom, yellow and black in diagonals.
cmy, black = bytearray(), bytearray()
for y in range(24):
    for x in range(24):
        cmy += bytes([x * 11, y * 11, ((x + y) * 5) % 256])
        black.append(((x - y) * 7) % 256 if x > y else 0)
enc = start(24, 24, extra=1)
ec = (C.c_uint32 * 32)()
L.JxlEncoderInitExtraChannelInfo(4, ec)
check(L.JxlEncoderSetExtraChannelInfo(enc, 0, ec), "black channel")
check(L.JxlEncoderSetICCProfile(enc, profile, C.c_size_t(len(profile))), "profile")
fs = frame(enc, cmy)
buf = (C.c_ubyte * len(black)).from_buffer(black)
check(L.JxlEncoderSetExtraChannelBuffer(fs, C.byref(PF(1, 2, 0, 0)), buf, C.c_size_t(len(black)), 0), "black samples")
open("libjxl_cmyk.jxl", "wb").write(finish(enc))
