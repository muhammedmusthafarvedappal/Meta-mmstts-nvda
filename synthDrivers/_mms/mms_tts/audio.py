# -*- coding: utf-8 -*-
"""Small audio helpers."""
import numpy as np


def shorten_gaps(wav, rate, max_gap, trim_edges=True):
    """Shorten the pauses between words so that speech sounds joined, not word by word.

    Silent stretches longer than max_gap seconds are cut down to max_gap. The beginning and the end
    of the sound are trimmed the same way."""
    n = len(wav)
    frame = max(1, int(rate * 0.01))
    nf = n // frame
    if nf < 8:
        return wav
    rms = np.sqrt((wav[:nf * frame].reshape(nf, frame) ** 2).mean(1))
    loud = rms[rms > 0.01]
    if len(loud) == 0:
        return wav
    thr = max(0.004, 0.025 * float(np.percentile(loud, 90)))   # real silence only (about -32 dB), not soft sounds
    silent = rms < thr
    keep = max(1, int(round(max_gap / 0.01)))
    out = []
    i = 0
    while i < nf:
        if not silent[i]:
            j = i
            while j < nf and not silent[j]:
                j += 1
            out.append(wav[i * frame:j * frame])
            i = j
            continue
        j = i
        while j < nf and silent[j]:
            j += 1
        run = j - i
        if run > keep and run >= 18:                    # only pauses longer than 0.18 s are shortened
            if not trim_edges and (i == 0 or j == nf):
                out.append(wav[i * frame:j * frame])
            elif i == 0 or j == nf:                    # edges: keep only a little
                cut = min(run, max(1, keep // 2))
                out.append(wav[i * frame:(i + cut) * frame] if i == 0 else wav[(j - cut) * frame:j * frame])
                if i == 0:
                    out[-1] = wav[(j - cut) * frame:j * frame]
            else:
                half = keep // 2
                out.append(wav[i * frame:(i + half) * frame])
                out.append(wav[(j - (keep - half)) * frame:j * frame])
        else:
            out.append(wav[i * frame:j * frame])
        i = j
    out.append(wav[nf * frame:])
    return np.concatenate(out) if out else wav
