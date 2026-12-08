"""Writes the libjxl_*.jxl fixtures. Needs numpy and imagecodecs, whose bundled libjxl is also driven directly here for
the frame features its wrapper does not expose. Run from this folder."""

import ctypes as C
import glob
import os

import imagecodecs
import numpy as np

L = C.CDLL(glob.glob(os.path.dirname(imagecodecs.__file__) + "/.dylibs/libjxl.0*")[0])
for f in ["JxlEncoderCreate", "JxlEncoderFrameSettingsCreate"]:
    getattr(L, f).restype = C.c_void_p


class PF(C.Structure): _fields_=[('n',C.c_uint32),('type',C.c_int),('endian',C.c_int),('align',C.c_size_t)]
class Blend(C.Structure): _fields_=[('mode',C.c_int),('source',C.c_uint32),('alpha',C.c_uint32),('clamp',C.c_int)]
class Layer(C.Structure): _fields_=[('crop',C.c_int),('x0',C.c_int32),('y0',C.c_int32),('w',C.c_uint32),('h',C.c_uint32),('blend',Blend),('save',C.c_uint32)]
class FH(C.Structure): _fields_=[('duration',C.c_uint32),('timecode',C.c_uint32),('name_length',C.c_uint32),('is_last',C.c_int),('layer',Layer)]
IDS=dict(effort=0,resampling=2,photon_noise=5,noise=6,dots=7,patches=8,epf=9,gaborish=10,modular=11,group_order=13,responsive=16,progressive_ac=17,qprogressive_ac=18,progressive_dc=19,palette=22,lossy_palette=23,color_transform=24,group_size=26,predictor=27)
def check(r,what):
    if r: raise RuntimeError(f'{what} {r}')
def encode(frames, distance=1.0, anim=False, **opts):
    """frames: list of arrays, or of (array, dict(x0,y0,mode,source,save,duration))"""
    frames=[f if isinstance(f,tuple) else (f,{}) for f in frames]
    first=frames[0][0]; first=first if first.ndim==3 else first[...,None]
    H,W,N=frames[0][1].get('canvas',first.shape[:2])+(first.shape[2],)
    bits=16 if first.dtype==np.uint16 else 32 if first.dtype==np.float32 else 8
    enc=C.c_void_p(L.JxlEncoderCreate(None))
    info=(C.c_uint32*64)(); L.JxlEncoderInitBasicInfo(info)
    info[1],info[2],info[3]=W,H,bits
    if first.dtype==np.float32: info[4]=8
    space=opts.pop('space',None); peak=opts.pop('peak',None)
    if peak: C.cast(info,C.POINTER(C.c_float))[5]=peak
    lossless=distance==0
    info[9]=int(lossless or opts.get('original',False)); opts.pop('original',None)
    gray=N<3; alpha=N in (2,4)
    info[13]=1 if gray else 3; info[14]=int(alpha); info[15]=bits if alpha else 0
    if opts.pop('premultiplied',False): info[17]=1
    if anim: info[11]=1; info[20]=10; info[21]=1
    check(L.JxlEncoderSetBasicInfo(enc,info),'info')
    col=(C.c_ubyte*256)(); L.JxlColorEncodingSetToSRGB(col,int(gray))
    if first.dtype==np.float32: L.JxlColorEncodingSetToLinearSRGB(col,int(gray))
    if space:
        class CE(C.Structure): _fields_=[('cs',C.c_int),('wp',C.c_int),('wxy',C.c_double*2),('pr',C.c_int),('rx',C.c_double*2),('gx',C.c_double*2),('bx',C.c_double*2),('tf',C.c_int),('gamma',C.c_double),('intent',C.c_int)]
        e=C.cast(col,C.POINTER(CE)).contents
        e.pr,e.tf=space[0],space[1]
        if len(space)>2: e.gamma=space[2]
    check(L.JxlEncoderSetColorEncoding(enc,col),'colour')
    for i,(a,o) in enumerate(frames):
        a=a if a.ndim==3 else a[...,None]
        fs=C.c_void_p(L.JxlEncoderFrameSettingsCreate(enc,None))
        if lossless: check(L.JxlEncoderSetFrameLossless(fs,1),'lossless')
        check(L.JxlEncoderSetFrameDistance(fs,C.c_float(distance)),'distance')
        for k,v in opts.items():
            if k=='photon_noise': check(L.JxlEncoderFrameSettingsSetFloatOption(fs,IDS[k],C.c_float(v)),k)
            else: check(L.JxlEncoderFrameSettingsSetOption(fs,IDS[k],C.c_int64(v)),k)
        if anim or len(frames)>1:
            h=FH(); L.JxlEncoderInitFrameHeader(C.byref(h))
            h.duration=o.get('duration',1 if anim else 0)
            l=h.layer
            if 'x0' in o: l.crop,l.x0,l.y0,l.w,l.h=1,o['x0'],o['y0'],a.shape[1],a.shape[0]
            l.blend.mode=o.get('mode',0); l.blend.source=o.get('source',0); l.save=o.get('save',0)
            check(L.JxlEncoderSetFrameHeader(fs,C.byref(h)),'frame header')
        a=np.ascontiguousarray(a)
        pf=PF(a.shape[2],{8:2,16:3,32:0}[bits],0,0)
        check(L.JxlEncoderAddImageFrame(fs,C.byref(pf),a.ctypes.data_as(C.c_void_p),C.c_size_t(a.nbytes)),'frame')
    L.JxlEncoderCloseInput(enc)
    out=bytearray(); buf=(C.c_ubyte*65536)()
    while True:
        nxt=C.c_void_p(C.addressof(buf)); avail=C.c_size_t(65536)
        r=L.JxlEncoderProcessOutput(enc,C.byref(nxt),C.byref(avail))
        out+=bytes(buf[:65536-avail.value])
        if r==0: break
        if r!=2: raise RuntimeError(f'process {r} {L.JxlEncoderGetError(enc)}')
    L.JxlEncoderDestroy(enc)
    return bytes(out)

import numpy as np, imagecodecs
y, x = np.mgrid[0:270, 0:300]
rgb = np.stack([(x * 3 + y * (c + 1) + x * y // 64) % 256 for c in range(3)], 2).astype(np.uint8)
k = (x // 7 + y // 5) % 5
palette = np.stack([k * 50 + c * 3 for c in range(3)], 2).astype(np.uint8)
gray = ((x * x + y * 977) % 65536).astype(np.uint16)
for name, a in [("rgb", rgb), ("palette", palette), ("gray16", gray)]:
    open(f"libjxl_{name}.jxl", "wb").write(imagecodecs.jpegxl_encode(a, lossless=True, effort=7))
c = np.arange(4)
smooth = (128 + 60 * np.sin((x[..., None] + 30 * c) / 23) + 50 * np.cos(y[..., None] / 31)).astype(np.uint8)
for name, a in [("lossy", smooth[..., :3]), ("lossy_alpha", smooth)]:
    open(f"libjxl_{name}.jxl", "wb").write(imagecodecs.jpegxl_encode(a, distance=0.5, effort=7, lossless=False))

# Frame features. `smooth` is the picture above: 300 by 270, so it spans more than one group.
rgb = smooth[..., :3]


def save(name, data):
    open(f"libjxl_{name}.jxl", "wb").write(data)


save("progressive", encode([rgb], distance=0.5, progressive_ac=1, progressive_dc=1))
save("squeeze", encode([rgb], distance=0, responsive=1, group_size=0))
save("modular_lossy", encode([rgb], distance=0.5, modular=1))
save("upsampled_noise", encode([rgb], distance=0.5, resampling=2, photon_noise=100))
# A second layer, cropped and partly off the canvas, over the first.
top = 255 - rgb[:60, :80]
save("layers", encode([(rgb, dict(save=1)), (top, dict(x0=-10, y0=30, source=1, canvas=(270, 300)))], distance=0))
# Repeated glyphs, which libjxl stores once and places as patches.
text = np.full((270, 300, 3), 255, np.uint8)
for i in range(0, 260, 16):
    for j in range(0, 290, 9):
        text[i : i + 10, j : j + 2] = 0
        text[i + 4 : i + 6, j : j + 7] = 0
save("patches", encode([text], distance=0.3, effort=7, patches=1))
# Floating-point samples, and a wide-gamut HDR space (Display P3 primaries, PQ curve).
save("float", encode([(rgb[:40, :60] / 255).astype(np.float32)], distance=0))
save("p3_pq", encode([rgb.astype(np.uint16) * 257], distance=0.5, space=(11, 16)))
