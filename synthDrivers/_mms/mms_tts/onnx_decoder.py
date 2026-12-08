# -*- coding: utf-8 -*-
"""Build the HiFi-GAN decoder of an MMS-TTS model as an ONNX graph (no onnx / torch package needed).

The graph is written directly in ONNX's protobuf wire format, so only numpy is needed to create it
and onnxruntime to run it."""
import struct


# ----------------------------------------------------------------------- protobuf encoding
def _varint(n):
    out = bytearray()
    n &= (1 << 64) - 1
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _tag(field, wire):
    return _varint((field << 3) | wire)


def _bytes(field, data):
    return _tag(field, 2) + _varint(len(data)) + data


def _str(field, s):
    return _bytes(field, s.encode("utf-8"))


def _int(field, v):
    return _tag(field, 0) + _varint(v)


def _float(field, v):
    return _tag(field, 5) + struct.pack("<f", v)


def _attr_ints(name, vals):
    return _bytes(5, _str(1, name) + b"".join(_int(8, v) for v in vals) + _int(20, 7))


def _attr_int(name, v):
    return _bytes(5, _str(1, name) + _int(3, v) + _int(20, 2))


def _attr_float(name, v):
    return _bytes(5, _str(1, name) + _float(2, v) + _int(20, 1))


def _node(op, inputs, outputs, name, attrs=b""):
    return _bytes(1, b"".join(_str(1, i) for i in inputs) + b"".join(_str(2, o) for o in outputs)
                  + _str(3, name) + _str(4, op) + attrs)


def _tensor(name, arr, half=False):
    if half:                                     # stored as float16 (data_type 10)
        arr = arr.astype("float16", copy=False)
        dtype = 10
    else:
        arr = arr.astype("float32", copy=False)
        dtype = 1
    body = b"".join(_int(1, d) for d in arr.shape) + _int(2, dtype) + _str(8, name) + _bytes(9, arr.tobytes())
    return _bytes(5, body)


def _value_info(field, name, dims):
    shape = b""
    for d in dims:
        shape += _bytes(1, _str(2, d) if isinstance(d, str) else _int(1, d))
    ttype = _bytes(1, _int(1, 1) + _bytes(2, shape))          # tensor_type { elem_type FLOAT, shape }
    return _bytes(field, _str(1, name) + _bytes(2, ttype))


# ----------------------------------------------------------------------- the decoder graph
def build_decoder(w, channels_in=192):
    """w: dict of float arrays with the 'decoder.*' weights (as stored in the model files)."""
    nodes = []
    inits = []
    counter = [0]

    def name(prefix):
        counter[0] += 1
        return "%s_%d" % (prefix, counter[0])

    def const(arr, label, half=True):
        """Weights are stored as float16 and turned back into float32 when the model is loaded.
        They came from float16 files, so this loses nothing."""
        import numpy as np
        n = name(label)
        if half:
            h = n + "_h"
            inits.append(_tensor(h, np.asarray(arr, dtype="float32"), half=True))
            nodes.append(_node("Cast", [h], [n], n + "_cast", _attr_int("to", 1)))
        else:
            inits.append(_tensor(n, np.asarray(arr, dtype="float32")))
        return n

    def conv(x, wk, bk, dilation, pad, kernel):
        ins = [x, const(w[wk], "w")]
        if bk is not None:
            ins.append(const(w[bk], "b"))
        out = name("conv")
        nodes.append(_node("Conv", ins, [out], out,
                           _attr_ints("dilations", [dilation]) + _attr_ints("kernel_shape", [kernel])
                           + _attr_ints("pads", [pad, pad]) + _attr_ints("strides", [1])))
        return out

    def leaky(x, slope):
        out = name("lrelu")
        nodes.append(_node("LeakyRelu", [x], [out], out, _attr_float("alpha", slope)))
        return out

    def add(a, b):
        out = name("add")
        nodes.append(_node("Add", [a, b], [out], out))
        return out

    rates = (8, 8, 2, 2)
    kernels = (16, 16, 4, 4)
    rk = (3, 7, 11)
    dil = (1, 3, 5)
    D = "decoder."
    x = conv("z", D + "conv_pre.weight", D + "conv_pre.bias", 1, 3, 7)
    for i in range(4):
        x = leaky(x, 0.1)
        up = name("up")
        nodes.append(_node("ConvTranspose",
                           [x, const(w[D + "upsampler.%d.weight" % i], "w"), const(w[D + "upsampler.%d.bias" % i], "b")],
                           [up], up,
                           _attr_ints("kernel_shape", [kernels[i]]) + _attr_ints("strides", [rates[i]])
                           + _attr_ints("pads", [(kernels[i] - rates[i]) // 2] * 2)))
        x = up
        acc = None
        for j in range(3):
            r = D + "resblocks.%d." % (i * 3 + j)
            h = x
            for m in range(3):
                res = h
                t = leaky(h, 0.1)
                t = conv(t, r + "convs1.%d.weight" % m, r + "convs1.%d.bias" % m, dil[m],
                         (rk[j] * dil[m] - dil[m]) // 2, rk[j])
                t = leaky(t, 0.1)
                t = conv(t, r + "convs2.%d.weight" % m, r + "convs2.%d.bias" % m, 1, (rk[j] - 1) // 2, rk[j])
                h = add(t, res)
            acc = h if acc is None else add(acc, h)
        div = name("avg")
        nodes.append(_node("Div", [acc, const([3.0], "three", half=False)], [div], div))
        x = div
    x = leaky(x, 0.01)
    x = conv(x, D + "conv_post.weight", None, 1, 3, 7)
    nodes.append(_node("Tanh", [x], ["wav"], "tanh_out"))
    graph = (b"".join(nodes) + _str(2, "mms_decoder") + b"".join(inits)
             + _value_info(11, "z", [1, channels_in, "frames"])
             + _value_info(12, "wav", [1, 1, "samples"]))
    model = _int(1, 8) + _str(2, "nvda-mms") + _bytes(7, graph) + _bytes(8, _str(1, "") + _int(2, 13))
    return model
