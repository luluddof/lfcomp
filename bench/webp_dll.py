"""Accès direct à libwebp par ctypes.

Pillow ne donne pas accès à sns_strength ni à sharp_yuv. Or sns_strength=50
(valeur par défaut) baisse le PSNR. On prend la DLL déjà fournie avec pygame.
"""
import ctypes as C
import importlib.util
from pathlib import Path

ABI = 0x020f  # version majeure 2 de l'interface d'encodage
CH_CONFIG = ("lossless quality:f method image_hint target_size target_PSNR:f segments sns_strength "
             "filter_strength filter_sharpness filter_type autofilter alpha_compression alpha_filtering "
             "alpha_quality pass_ show_compressed preprocessing partitions partition_limit "
             "emulate_jpeg_size thread_level low_memory near_lossless exact use_delta_palette "
             "use_sharp_yuv qmin qmax").split()


class Config(C.Structure):
    _fields_ = [(n.split(":")[0], C.c_float if ":f" in n else C.c_int) for n in CH_CONFIG]


class Picture(C.Structure):
    _fields_ = [("use_argb", C.c_int), ("colorspace", C.c_int), ("width", C.c_int), ("height", C.c_int),
                ("y", C.c_void_p), ("u", C.c_void_p), ("v", C.c_void_p),
                ("y_stride", C.c_int), ("uv_stride", C.c_int),
                ("a", C.c_void_p), ("a_stride", C.c_int), ("pad1", C.c_uint32 * 2),
                ("argb", C.c_void_p), ("argb_stride", C.c_int), ("pad2", C.c_uint32 * 3),
                ("writer", C.c_void_p), ("custom_ptr", C.c_void_p),
                ("extra_info_type", C.c_int), ("extra_info", C.c_void_p), ("stats", C.c_void_p),
                ("error_code", C.c_int), ("progress_hook", C.c_void_p), ("user_data", C.c_void_p),
                ("pad3", C.c_uint32 * 3), ("pad4", C.c_void_p), ("pad5", C.c_void_p),
                ("pad6", C.c_uint32 * 8), ("memory_", C.c_void_p), ("memory_argb_", C.c_void_p),
                ("pad7", C.c_void_p * 2)]


class Writer(C.Structure):
    _fields_ = [("mem", C.c_void_p), ("size", C.c_size_t), ("max_size", C.c_size_t), ("pad", C.c_uint32)]


_L = None


def lib():
    global _L
    if _L is None:
        import os
        d = Path(importlib.util.find_spec("pygame").origin).parent
        os.add_dll_directory(str(d))
        _L = C.CDLL(str(d / "libwebp-7.dll"))
        _L.WebPPictureImportRGB.argtypes = [C.c_void_p, C.c_char_p, C.c_int]
        _L.WebPConfigInitInternal.argtypes = [C.c_void_p, C.c_int, C.c_float, C.c_int]
    return _L


def encode(rgb, q, **opts):
    """rgb uint8 HxWx3 -> octets d'un fichier WebP."""
    L = lib()
    c, p, w = Config(), Picture(), Writer()
    assert L.WebPConfigInitInternal(C.byref(c), 0, float(q), ABI)
    assert L.WebPPictureInitInternal(C.byref(p), ABI)
    # Contrôle de la structure : ces valeurs par défaut sont connues.
    # (qmin et qmax n'existent pas dans les DLL avant 1.2.1.)
    assert (c.segments, c.sns_strength, c.filter_strength, c.near_lossless) == (4, 50, 60, 100)
    c.method = 6
    for k, v in opts.items():
        assert hasattr(c, k), k
        setattr(c, k, v)
    assert L.WebPValidateConfig(C.byref(c))
    p.height, p.width = rgb.shape[:2]
    p.use_argb = 1 if c.use_sharp_yuv else 0
    L.WebPMemoryWriterInit(C.byref(w))
    p.writer = C.cast(L.WebPMemoryWrite, C.c_void_p)
    p.custom_ptr = C.cast(C.byref(w), C.c_void_p)
    assert L.WebPPictureImportRGB(C.byref(p), rgb.tobytes(), rgb.shape[1] * 3)
    ok = L.WebPEncode(C.byref(c), C.byref(p))
    data = C.string_at(w.mem, w.size) if ok else b""
    err = p.error_code
    L.WebPPictureFree(C.byref(p))
    L.WebPMemoryWriterClear(C.byref(w))
    if not ok:
        raise RuntimeError(f"WebPEncode : erreur {err}")
    return data
