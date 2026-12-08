# -*- coding: utf-8 -*-
"""VITS (MMS-TTS) inference with numpy only. Follows the structure of Hugging Face's VitsModel."""
import math

import numpy as np

F32 = np.float32


# ----------------------------------------------------------------------- primitives
def conv1d(x, w, b=None, dilation=1, padding=0, groups=1):
    """x: [C, T]; w: [Cout, Cin/groups, K]. Returns [Cout, T']."""
    cout, cing, k = w.shape
    c, t = x.shape
    if padding:
        x = np.pad(x, ((0, 0), (padding, padding)))
    tout = x.shape[1] - dilation * (k - 1)
    if groups == 1:
        if k == 1:
            y = w[:, :, 0] @ x[:, :tout]
        else:
            wt = np.ascontiguousarray(w.transpose(2, 0, 1))
            y = wt[0] @ x[:, 0:tout]
            tmp = np.empty_like(y)
            for i in range(1, k):
                np.matmul(wt[i], x[:, i * dilation:i * dilation + tout], out=tmp)
                y += tmp
    else:                                    # depthwise (groups == channels)
        y = np.zeros((cout, tout), dtype=F32)
        for i in range(k):
            y += w[:, 0, i:i + 1] * x[:, i * dilation:i * dilation + tout]
    if b is not None:
        y += b[:, None]
    return y


def conv_transpose1d(x, w, b, stride, padding):
    """x: [Cin, T]; w: [Cin, Cout, K] -> [Cout, (T-1)*stride - 2*padding + K]."""
    cin, cout, k = w.shape
    t = x.shape[1]
    z = (w.reshape(cin, cout * k).T @ x).reshape(cout, k, t)
    full = np.zeros((cout, (t - 1) * stride + k), dtype=F32)
    for i in range(k):
        full[:, i:i + stride * (t - 1) + 1:stride] += z[:, i, :]
    out = full[:, padding:full.shape[1] - padding] if padding else full
    return out + b[:, None]


def layer_norm(x, w, b, eps=1e-5):
    """x: [T, C] normalised over C."""
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def gelu(x):
    erf = _erf(x / math.sqrt(2.0))
    return 0.5 * x * (1.0 + erf)


def _erf(x):
    # Abramowitz-Stegun 7.1.26 is too coarse; use the exact series via numpy's math.erf vectorised
    return _verf(x)


_verf = np.vectorize(math.erf, otypes=[F32])


def leaky_relu(x, slope):
    y = x * F32(slope)
    np.maximum(x, y, out=y)
    return y


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def softplus(x):
    return np.logaddexp(x, 0.0)


# ----------------------------------------------------------------------- model
class Cancelled(Exception):
    pass


class Vits(object):
    def __init__(self, weights, hidden=192, heads=2, window=4, layers=6, noise_scale=0.667,
                 noise_scale_duration=0.8, sampling_rate=16000):
        self.w = {k: np.asarray(v, dtype=F32) for k, v in weights.items()}
        self.hidden = hidden
        self.heads = heads
        self.window = window
        self.layers = layers
        self.noise_scale = noise_scale
        self.noise_scale_duration = noise_scale_duration
        self.sampling_rate = sampling_rate
        self.ort = None                     # onnxruntime session for the decoder, when available
        self._run_options = None
        self.fixed_frames = 0               # >0: always give the decoder this many frames (graphics card)

    # -- text encoder ---------------------------------------------------------
    def _rel_embeddings(self, emb, length):
        pad = max(length - (self.window + 1), 0)
        if pad > 0:
            emb = np.pad(emb, ((0, 0), (pad, pad), (0, 0)))
        start = max((self.window + 1) - length, 0)
        return emb[:, start:start + 2 * length - 1]

    @staticmethod
    def _rel_to_abs(x):                      # x: [bh, L, 2L-1]
        bh, length, _ = x.shape
        x = np.pad(x, ((0, 0), (0, 0), (0, 1)))
        flat = x.reshape(bh, length * 2 * length)
        flat = np.pad(flat, ((0, 0), (0, length - 1)))
        return flat.reshape(bh, length + 1, 2 * length - 1)[:, :length, length - 1:]

    @staticmethod
    def _abs_to_rel(x):                      # x: [bh, L, L]
        bh, length, _ = x.shape
        x = np.pad(x, ((0, 0), (0, 0), (0, length - 1)))
        flat = x.reshape(bh, length * (2 * length - 1))
        flat = np.pad(flat, ((0, 0), (length, 0)))
        return flat.reshape(bh, length, 2 * length)[:, :, 1:]

    def _attention(self, h, p):               # h: [T, C]
        w = self.w
        T, C = h.shape
        nh = self.heads
        hd = C // nh
        q = (h @ w[p + "q_proj.weight"].T + w[p + "q_proj.bias"]) * (hd ** -0.5)
        k = h @ w[p + "k_proj.weight"].T + w[p + "k_proj.bias"]
        v = h @ w[p + "v_proj.weight"].T + w[p + "v_proj.bias"]
        q = q.reshape(T, nh, hd).transpose(1, 0, 2)           # [nh, T, hd]
        k = k.reshape(T, nh, hd).transpose(1, 0, 2)
        v = v.reshape(T, nh, hd).transpose(1, 0, 2)
        scores = q @ k.transpose(0, 2, 1)                       # [nh, T, T]
        key_rel = self._rel_embeddings(w[p + "emb_rel_k"], T)   # [1, 2T-1, hd]
        rel_logits = q @ key_rel.transpose(0, 2, 1)             # [nh, T, 2T-1]
        scores = scores + self._rel_to_abs(rel_logits)
        attn = softmax(scores, -1)
        out = attn @ v                                          # [nh, T, hd]
        val_rel = self._rel_embeddings(w[p + "emb_rel_v"], T)   # [1, 2T-1, hd]
        out = out + self._abs_to_rel(attn) @ val_rel
        out = out.transpose(1, 0, 2).reshape(T, C)
        return out @ w[p + "out_proj.weight"].T + w[p + "out_proj.bias"]

    def text_encoder(self, ids):
        w = self.w
        h = w["text_encoder.embed_tokens.weight"][ids] * math.sqrt(self.hidden)   # [T, C]
        for i in range(self.layers):
            p = "text_encoder.encoder.layers.%d." % i
            a = self._attention(h, p + "attention.")
            h = layer_norm(h + a, w[p + "layer_norm.weight"], w[p + "layer_norm.bias"])
            x = h.T
            x = conv1d(x, w[p + "feed_forward.conv_1.weight"], w[p + "feed_forward.conv_1.bias"], padding=1)
            x = np.maximum(x, 0)
            x = conv1d(x, w[p + "feed_forward.conv_2.weight"], w[p + "feed_forward.conv_2.bias"], padding=1)
            h = layer_norm(h + x.T, w[p + "final_layer_norm.weight"], w[p + "final_layer_norm.bias"])
        stats = conv1d(h.T, w["text_encoder.project.weight"], w["text_encoder.project.bias"])   # [384, T]
        means, logvar = stats[:self.hidden], stats[self.hidden:]
        return h.T, means, logvar

    # -- dilated depth separable conv ----------------------------------------
    def _dds(self, x, p, cond=None):          # x: [C, T]
        w = self.w
        if cond is not None:
            x = x + cond
        for i in range(3):
            d = 3 ** i
            h = conv1d(x, w[p + "convs_dilated.%d.weight" % i], w[p + "convs_dilated.%d.bias" % i],
                       dilation=d, padding=(3 * d - d) // 2, groups=x.shape[0])
            h = layer_norm(h.T, w[p + "norms_1.%d.weight" % i], w[p + "norms_1.%d.bias" % i]).T
            h = gelu(h)
            h = conv1d(h, w[p + "convs_pointwise.%d.weight" % i], w[p + "convs_pointwise.%d.bias" % i])
            h = layer_norm(h.T, w[p + "norms_2.%d.weight" % i], w[p + "norms_2.%d.bias" % i]).T
            h = gelu(h)
            x = x + h
        return x

    # -- rational quadratic spline (reverse), linear tails ---------------------
    @staticmethod
    def _spline_reverse(x, uw, uh, ud, tail_bound=5.0, min_w=1e-3, min_h=1e-3, min_d=1e-3):
        """x: [T]; uw, uh: [T, nb]; ud: [T, nb-1]. Returns [T]."""
        nb = uw.shape[-1]
        out = x.copy()
        inside = (x >= -tail_bound) & (x <= tail_bound)
        if not inside.any():
            return out
        xi = x[inside]
        uwi, uhi, udi = uw[inside], uh[inside], ud[inside]
        const = math.log(math.exp(1 - min_d) - 1)
        udi = np.pad(udi, ((0, 0), (1, 1)), constant_values=const)
        widths = softmax(uwi, -1)
        widths = min_w + (1 - min_w * nb) * widths
        cumw = np.cumsum(widths, -1)
        cumw = np.pad(cumw, ((0, 0), (1, 0)))
        cumw = 2 * tail_bound * cumw - tail_bound
        cumw[:, 0] = -tail_bound
        cumw[:, -1] = tail_bound
        widths = cumw[:, 1:] - cumw[:, :-1]
        derivs = min_d + softplus(udi)
        heights = softmax(uhi, -1)
        heights = min_h + (1 - min_h * nb) * heights
        cumh = np.cumsum(heights, -1)
        cumh = np.pad(cumh, ((0, 0), (1, 0)))
        cumh = 2 * tail_bound * cumh - tail_bound
        cumh[:, 0] = -tail_bound
        cumh[:, -1] = tail_bound
        heights = cumh[:, 1:] - cumh[:, :-1]
        loc = cumh.copy()
        loc[:, -1] += 1e-6
        idx = (xi[:, None] >= loc).sum(-1) - 1
        idx = np.clip(idx, 0, nb - 1)
        r = np.arange(len(xi))
        in_cumw = cumw[r, idx]
        in_w = widths[r, idx]
        in_cumh = cumh[r, idx]
        delta = heights / widths
        in_delta = delta[r, idx]
        in_d = derivs[r, idx]
        in_d1 = derivs[:, 1:][r, idx]
        in_h = heights[r, idx]
        a = (xi - in_cumh) * (in_d + in_d1 - 2 * in_delta) + in_h * (in_delta - in_d)
        b = in_h * in_d - (xi - in_cumh) * (in_d + in_d1 - 2 * in_delta)
        c = -in_delta * (xi - in_cumh)
        disc = np.maximum(b * b - 4 * a * c, 0.0)
        root = (2 * c) / (-b - np.sqrt(disc))
        out[inside] = root * in_w + in_cumw
        return out

    # -- stochastic duration predictor (reverse) ------------------------------
    def duration(self, enc, rng):
        """enc: [C, T] text-encoder output. Returns log-duration [T]."""
        w = self.w
        P = "duration_predictor."
        T = enc.shape[1]
        x = conv1d(enc, w[P + "conv_pre.weight"], w[P + "conv_pre.bias"])
        x = self._dds(x, P + "conv_dds.")
        x = conv1d(x, w[P + "conv_proj.weight"], w[P + "conv_proj.bias"])          # global conditioning
        lat = rng.standard_normal((2, T)).astype(F32) * self.noise_scale_duration
        order = [4, 3, 2, 0]                                                          # reversed, minus the useless flow
        for n in order:
            lat = lat[::-1].copy()                                                    # flip channels
            fp = P + "flows.%d." % n
            if n == 0:
                lat = (lat - w[fp + "translate"]) * np.exp(-w[fp + "log_scale"])
            else:
                first, second = lat[:1], lat[1:]
                h = conv1d(first, w[fp + "conv_pre.weight"], w[fp + "conv_pre.bias"])
                h = self._dds(h, fp + "conv_dds.", cond=x)
                h = conv1d(h, w[fp + "conv_proj.weight"], w[fp + "conv_proj.bias"])    # [29, T]
                h = h.T                                                               # [T, 29]
                nb = 10
                uw = h[:, :nb] / math.sqrt(self.hidden)
                uh = h[:, nb:2 * nb] / math.sqrt(self.hidden)
                ud = h[:, 2 * nb:]
                second = self._spline_reverse(second[0], uw, uh, ud)[None]
                lat = np.concatenate([first, second], 0)
        return lat[0]

    # -- residual coupling flow (reverse) --------------------------------------
    def _wavenet(self, x, p):
        w = self.w
        hid = self.hidden
        out = np.zeros_like(x)
        for i in range(4):
            h = conv1d(x, w[p + "in_layers.%d.weight" % i], w[p + "in_layers.%d.bias" % i], padding=2)
            acts = np.tanh(h[:hid]) * (1.0 / (1.0 + np.exp(-h[hid:])))
            rs = conv1d(acts, w[p + "res_skip_layers.%d.weight" % i], w[p + "res_skip_layers.%d.bias" % i])
            if i < 3:
                x = x + rs[:hid]
                out = out + rs[hid:]
            else:
                out = out + rs
        return out

    def flow_reverse(self, z):
        w = self.w
        half = self.hidden // 2
        for n in (3, 2, 1, 0):
            z = z[::-1].copy()
            p = "flow.flows.%d." % n
            first, second = z[:half], z[half:]
            h = conv1d(first, w[p + "conv_pre.weight"], w[p + "conv_pre.bias"])
            h = self._wavenet(h, p + "wavenet.")
            mean = conv1d(h, w[p + "conv_post.weight"], w[p + "conv_post.bias"])
            second = second - mean
            z = np.concatenate([first, second], 0)
        return z

    # -- HiFi-GAN decoder -------------------------------------------------------
    def decoder(self, z):
        w = self.w
        D = "decoder."
        x = conv1d(z, w[D + "conv_pre.weight"], w[D + "conv_pre.bias"], padding=3)
        rates = (8, 8, 2, 2)
        kernels = (16, 16, 4, 4)
        rk = (3, 7, 11)
        dil = (1, 3, 5)
        for i in range(4):
            x = leaky_relu(x, 0.1)
            x = conv_transpose1d(x, w[D + "upsampler.%d.weight" % i], w[D + "upsampler.%d.bias" % i],
                                 rates[i], (kernels[i] - rates[i]) // 2)
            acc = None
            for j in range(3):
                r = D + "resblocks.%d." % (i * 3 + j)
                h = x
                for m in range(3):
                    res = h
                    t = leaky_relu(h, 0.1)
                    t = conv1d(t, w[r + "convs1.%d.weight" % m], w[r + "convs1.%d.bias" % m],
                               dilation=dil[m], padding=(rk[j] * dil[m] - dil[m]) // 2)
                    t = leaky_relu(t, 0.1)
                    t = conv1d(t, w[r + "convs2.%d.weight" % m], w[r + "convs2.%d.bias" % m],
                               padding=(rk[j] - 1) // 2)
                    h = t + res
                acc = h if acc is None else acc + h
            x = acc / 3.0
        x = leaky_relu(x, 0.01)
        x = conv1d(x, w[D + "conv_post.weight"], None, padding=3)
        return np.tanh(x)[0]

    # -- full synthesis -----------------------------------------------------------
    def plan(self, ids, speaking_rate=1.0, seed=555, noise_scale=None, noise_scale_duration=None,
             cancel=None):
        """Text encoder + duration + flow. Returns the latent sequence z: [192, frames]."""
        if noise_scale is not None:
            self.noise_scale = noise_scale
        if noise_scale_duration is not None:
            self.noise_scale_duration = noise_scale_duration
        check = cancel or (lambda: False)
        rng = np.random.default_rng(seed)
        ids = np.asarray(ids, dtype=np.int64)
        enc, means, logvar = self.text_encoder(ids)
        if check():
            raise Cancelled()
        logd = self.duration(enc, rng)
        dur = np.maximum(np.ceil(np.exp(logd) * (1.0 / speaking_rate)).astype(np.int64), 0)
        if dur.sum() == 0:
            return None
        means_e = np.repeat(means, dur, axis=1)
        logv_e = np.repeat(logvar, dur, axis=1)
        z = means_e + rng.standard_normal(means_e.shape).astype(F32) * np.exp(logv_e) * self.noise_scale
        if check():
            raise Cancelled()
        return self.flow_reverse(z.astype(F32))

    def attach_onnx(self, session):
        """Use an onnxruntime session for the decoder after checking it against the numpy decoder."""
        rng = np.random.default_rng(7)
        frames = 40 if self.fixed_frames else 12
        z = rng.standard_normal((self.hidden, frames)).astype(F32) * 0.7
        ref = self.decoder(z)
        if self.fixed_frames:
            out = self._ort_run(session, z)
        else:
            out = session.run(None, {"z": z[None]})[0][0, 0]
        self._run_options = None
        if out.shape != ref.shape:
            raise RuntimeError("the onnxruntime decoder has the wrong output size")
        keep = (frames - 12) * 256 if self.fixed_frames else len(ref)    # the padded end differs a little
        diff = float(np.abs(out[:keep] - ref[:keep]).max())
        if diff > 1e-3:
            raise RuntimeError("the onnxruntime decoder does not match (max difference %.3g)" % diff)
        self.ort = session

    def _ort_run(self, session, zw):
        """Run the onnxruntime decoder; with fixed_frames the input is padded to a constant size,
        which graphics cards need to avoid preparing the network again for every length."""
        frames = zw.shape[1]
        if self.fixed_frames and frames < self.fixed_frames:
            zw = np.pad(zw, ((0, 0), (0, self.fixed_frames - frames)))
        opts = self._new_run_options()
        try:
            wav = session.run(None, {"z": zw[None]}, opts)[0][0, 0]
        except Exception:
            if opts is not None and getattr(opts, "terminate", False):
                raise Cancelled()
            raise
        return wav[:frames * 256] if self.fixed_frames else wav

    def _new_run_options(self):
        try:
            import onnxruntime
            self._run_options = onnxruntime.RunOptions()
            return self._run_options
        except Exception:
            return None

    def abort(self):
        """Stop the onnxruntime call that is running (called from another thread)."""
        opts = self._run_options
        if opts is not None:
            opts.terminate = True

    def _decode(self, zw):
        if self.ort is not None:
            return self._ort_run(self.ort, zw)
        return self.decoder(zw)

    def decode_stream(self, z, window=28, context=10, cancel=None):
        """Yield waveform pieces (float32) so that playback can start early."""
        check = cancel or (lambda: False)
        T = z.shape[1]
        hop = 256
        if self.ort is not None and window < 10 ** 8:
            window = max(window, 44)         # bigger pieces: onnxruntime is fast and has a call overhead
        if self.ort is not None and self.fixed_frames:       # graphics card: constant size pieces
            context = 10
            window = self.fixed_frames - 2 * context
        start = 0
        while start < T:
            if check():
                raise Cancelled()
            n = min(window, T - start)
            lo = max(0, start - context)
            hi = min(T, start + n + context)
            wav = self._decode(np.ascontiguousarray(z[:, lo:hi]))
            yield wav[(start - lo) * hop:(start - lo + n) * hop].astype(F32)
            start += n

    def synthesize(self, ids, speaking_rate=1.0, seed=555):
        """Whole utterance in one go (used by the tests)."""
        z = self.plan(ids, speaking_rate, seed)
        if z is None:
            return np.zeros(0, dtype=F32)
        return np.concatenate(list(self.decode_stream(z, window=10 ** 9, context=0)))
