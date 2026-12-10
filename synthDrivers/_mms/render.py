# -*- coding: utf-8 -*-
"""Text to an audio file with the downloaded MMS voices (WAV, saved in the Downloads folder)."""
import os
import time
import wave

from . import common


def downloads_folder():
    d = os.path.join(os.path.expanduser("~"), "Downloads")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
    return d


def render_to_wav(text, voice, rate_percent=50, progress=lambda f: None, cancel=lambda: False, out_dir=None):
    from .mms_tts.frontend import take_piece
    np = common.import_numpy()
    model, fe = common.load_engine(voice)
    speed = 2.0 ** ((rate_percent - 50) / 35.0)
    chunks = []
    rest = text.strip()
    total = max(1, len(rest))
    done = 0
    while rest:
        if cancel():
            raise RuntimeError("cancelled")
        piece, pause, rest = take_piece(rest, 100)
        done += len(piece)
        ids = fe.ids(piece) if piece else None
        if ids:
            z = model.plan(ids, speed, noise_scale=0.4, noise_scale_duration=0.55, cancel=cancel)
            if z is not None:
                chunks.append(np.concatenate(list(model.decode_stream(z, window=10 ** 9, context=0, cancel=cancel))))
        if pause > 0:
            chunks.append(np.zeros(int(16000 * pause / 1000.0 / max(0.6, speed ** 0.5)), dtype=np.float32))
        progress(min(1.0, done / float(total)))
    if not chunks:
        raise RuntimeError("there was nothing to speak in the text")
    audio = np.concatenate(chunks)
    peak = float(np.abs(audio).max())
    if peak > 0.95:
        audio = audio * (0.95 / peak)
    out = os.path.join(out_dir or downloads_folder(), "MMS-%s-%s.wav" % (voice, time.strftime("%Y%m%d-%H%M%S")))
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())
    return out
