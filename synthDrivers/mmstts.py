# -*- coding: utf-8 -*-
"""NVDA synthesizer: Meta MMS-TTS (VITS) voices running with numpy."""
import hashlib
import heapq
import os
import queue
import threading
import time
from collections import OrderedDict

import config
import nvwave
from autoSettingsUtils.driverSetting import NumericDriverSetting
from logHandler import log
from speech.commands import BreakCommand, CharacterModeCommand, IndexCommand, LangChangeCommand
from synthDriverHandler import SynthDriver, VoiceInfo, synthDoneSpeaking, synthIndexReached

from ._mms import common

_RATE_HZ = 16000
# id -> (display name, NVDA language code); English is first and therefore the default
# gain that brings each model to the same loudness (measured on sample sentences)
_BASE_GAIN = {"fas": 1.0, "eng": 1.22, "hin": 0.86, "rus": 1.1, "mal": 1.0, "ara": 1.76, "ukr": 1.1}
_TARGET_RMS = 1.0          # the gains above already include the target level


def _numeric(id_, label, default):
    try:
        return NumericDriverSetting(id_, label, availableInSettingsRing=True, defaultVal=default,
                                    minVal=0, maxVal=100, minStep=1, normalStep=5, largeStep=10)
    except TypeError:
        return NumericDriverSetting(id_, label, True, default)


class _Notifier(object):
    """Calls NVDA's index / done notifications on time, using our own clock.

    The sound card callbacks are not reliable for this, and NVDA waits for these notifications
    before it sends the next part of a long announcement."""

    def __init__(self):
        self._heap = []
        self._seq = 0
        self._cond = threading.Condition()
        self._alive = True
        threading.Thread(target=self._run, daemon=True, name="mms-notify").start()

    def schedule(self, due, fn):
        with self._cond:
            self._seq += 1
            heapq.heappush(self._heap, (due, self._seq, fn))
            self._cond.notify()

    def clear(self):
        with self._cond:
            del self._heap[:]

    def stop(self):
        with self._cond:
            self._alive = False
            self._cond.notify()

    def _run(self):
        while True:
            with self._cond:
                while self._alive and not self._heap:
                    self._cond.wait()
                if not self._alive:
                    return
                due, _, fn = self._heap[0]
                delay = due - time.time()
                if delay > 0:
                    self._cond.wait(delay)
                    continue
                heapq.heappop(self._heap)
            try:
                fn()
            except Exception:
                log.error("MMS TTS: notification failed", exc_info=True)


class SynthDriver(SynthDriver):
    name = "mmstts"
    description = "MMS TTS (1100 languages)"
    supportedSettings = (
        SynthDriver.VoiceSetting(),
        SynthDriver.RateSetting(),
        SynthDriver.PitchSetting(),
        _numeric("volume", "Volume", 50),
        _numeric("variation", "Voice variation", 35),
        _numeric("gap", "Sentence pause length", 50),
        _numeric("wordgap", "Gaps between words", 40),
    )
    supportedCommands = {IndexCommand, CharacterModeCommand, LangChangeCommand, BreakCommand}
    supportedNotifications = {synthIndexReached, synthDoneSpeaking}

    @classmethod
    def check(cls):
        return True

    def __init__(self):
        super().__init__()
        try:
            for attempt in range(4):                    # right after Windows starts, antivirus programs may block files
                try:
                    self._np = common.import_numpy()
                    break
                except ImportError:
                    raise                               # not downloaded yet: the message below tells what to do
                except Exception:
                    log.error("MMS TTS: numpy could not be loaded (try %d)" % (attempt + 1), exc_info=True)
                    time.sleep(1.5)
            else:
                raise RuntimeError("MMS TTS: numpy could not be loaded")
        except ImportError:
            msg = ("MMS TTS needs numpy, which has not been downloaded yet. Open the NVDA "
                   "menu, Tools, MMS TTS voices.")
            log.error(msg)
            raise RuntimeError(msg)
        self._ready = common.installed()
        if not self._ready:
            msg = ("No MMS TTS voices have been downloaded yet. Open the NVDA menu, Tools, "
                   "MMS TTS voices.")
            log.error(msg)
            raise RuntimeError(msg)
        self._voice = "eng" if "eng" in self._ready else self._ready[0]
        common.set_last_voice(self._voice)
        self._rate = 50
        self._pitch = 50
        self._volume = 50
        self._variation = 35
        self._gap = 50
        self._wordgap = 40
        self._computeLock = threading.Lock()   # one calculation at a time
        self._lastSpeak = 0.0
        self._prefillBusy = False
        self._stopPrefill = False
        self._cache = OrderedDict()
        self._reported = {}
        self._synthTime = 0.5                # typical time to make one announcement
        self._rtf = None                     # computing time per second of audio
        self._spc = 0.075                    # seconds of speech per character (measured while speaking)
        self._gen = 0
        self._playEnd = 0.0                  # when the audio fed so far will have been played
        self._notifier = _Notifier()
        self._player = None
        self._playerLock = threading.RLock()
        self._q = queue.Queue()
        self._alive = True
        self._thread = threading.Thread(target=self._worker, daemon=True, name="mmstts")
        self._thread.start()
        threading.Thread(target=self._preload, args=(self._voice,), daemon=True, name="mms-load").start()

    # ------------------------------------------------------------ settings
    def _get_availableVoices(self):
        return OrderedDict((v, VoiceInfo(v, common.voice_name(v), common.voice_lang(v))) for v in self._ready)

    def _get_voice(self):
        return self._voice

    def _set_voice(self, v):
        if v in self._ready and v != self._voice:
            self._voice = v
            common.set_last_voice(v)
            threading.Thread(target=self._preload, args=(v,), daemon=True, name="mms-load").start()

    def _get_language(self):
        return common.voice_lang(self._voice)

    def _get_rate(self):
        return self._rate

    def _set_rate(self, v):
        self._rate = int(v)

    def _get_pitch(self):
        return self._pitch

    def _set_pitch(self, v):
        self._pitch = int(v)

    def _get_volume(self):
        return self._volume

    def _set_volume(self, v):
        self._volume = int(v)

    def _get_variation(self):
        return self._variation

    def _set_variation(self, v):
        self._variation = int(v)

    def _get_wordgap(self):
        return self._wordgap

    def _set_wordgap(self, v):
        self._wordgap = int(v)

    def _get_gap(self):
        return self._gap

    def _set_gap(self, v):
        self._gap = int(v)

    # ---------------------------------------------------------- speaking
    def _voiceForLang(self, lang, current):
        if not lang:
            return current
        lang = lang.replace("-", "_")
        base = lang.split("_")[0]
        for v in self._ready:
            if common.voice_lang(v) == lang:
                return v
        for v in self._ready:
            if common.voice_lang(v).split("_")[0] == base:
                return v
        return current

    def speak(self, speechSequence):
        self._lastSpeak = time.time()
        if self._prefillBusy:
            self._stopPrefill = True
            common.abort_running()                   # only the background job is calculating now
        gen = self._gen
        voice = self._voice
        P = {"rate": self._rate, "pitch": self._pitch, "vol": self._volume,
             "var": self._variation, "gap": self._gap, "wgap": self._wordgap}
        buf = []

        def flush():
            text = "".join(buf).strip()
            del buf[:]
            if text:
                self._q.put((gen, "text", text, voice, P))

        for item in speechSequence:
            if isinstance(item, str):
                buf.append(item)
            elif isinstance(item, IndexCommand):
                flush()
                self._q.put((gen, "index", item.index, voice, P))
            elif isinstance(item, BreakCommand):
                flush()
                self._q.put((gen, "break", item.time, voice, P))
            elif isinstance(item, LangChangeCommand):
                flush()
                voice = self._voiceForLang(item.lang, self._voice)
        flush()
        self._q.put((gen, "done", None, voice, P))

    def cancel(self):
        self._gen += 1
        self._notifier.clear()
        self._playEnd = 0.0
        common.abort_running()                       # stop a calculation that is in progress
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        with self._playerLock:
            if self._player:
                try:
                    self._player.stop()
                except Exception:
                    pass

    def pause(self, switch):
        with self._playerLock:
            if self._player:
                try:
                    self._player.pause(switch)
                except Exception:
                    pass

    def terminate(self):
        self._alive = False
        self.cancel()
        self._q.put(None)
        self._notifier.stop()
        self._thread.join(3)
        with self._playerLock:
            if self._player:
                try:
                    self._player.close()
                except Exception:
                    pass
                self._player = None

    # ------------------------------------------------------------ worker
    def _ensurePlayer(self):
        with self._playerLock:
            if self._player is None:
                try:
                    dev = config.conf["audio"]["outputDevice"]
                except Exception:
                    dev = config.conf["speech"]["outputDevice"]
                kw = dict(channels=1, samplesPerSec=_RATE_HZ, bitsPerSample=16,
                          outputDevice=dev, wantDucking=False)
                try:
                    self._player = nvwave.WavePlayer(**kw)
                except TypeError:
                    kw.pop("wantDucking", None)
                    self._player = nvwave.WavePlayer(**kw)
            return self._player

    def _feed(self, data):
        self._ensurePlayer().feed(data)
        now = time.time()
        self._playEnd = max(self._playEnd, now) + len(data) / float(2 * _RATE_HZ)

    @staticmethod
    def _silence(ms):
        return b"\0\0" * int(_RATE_HZ * ms / 1000.0)

    @staticmethod
    def _lowerPriority():
        """Run the heavy calculation below normal priority so the system stays responsive."""
        try:
            import ctypes
            k = ctypes.windll.kernel32
            k.SetThreadPriority(k.GetCurrentThread(), -1)       # THREAD_PRIORITY_BELOW_NORMAL
        except Exception:
            pass

    def _worker(self):
        self._lowerPriority()
        while self._alive:
            item = self._q.get()
            if item is None:
                break
            gen, kind, arg, voice, P = item
            if gen != self._gen:
                continue
            try:
                if kind == "text":
                    t0 = time.time()
                    self._speakText(arg, voice, P, gen)
                    if gen == self._gen:
                        self._synthTime = 0.5 * self._synthTime + 0.5 * (time.time() - t0)
                elif kind == "index":
                    # the sound of this part is now queued: NVDA may send the next part at once, so that
                    # the next sentence is being calculated while this one is still playing
                    self._notifier.schedule(time.time(),
                                            lambda i=arg: synthIndexReached.notify(synth=self, index=i))
                elif kind == "break":
                    self._feed(self._silence(arg))
                elif kind == "done":
                    self._notifier.schedule(
                        max(time.time(), self._playEnd) + 0.02,
                        lambda: synthDoneSpeaking.notify(synth=self))
            except Exception:
                log.error("mms worker error", exc_info=True)

    # ---------------------------------------------------------- models
    def _load(self, voice):
        return common.load_engine(voice)

    def _preload(self, voice):
        """Load the model and run a tiny warm-up so that the first sentence is not slow."""
        try:
            self._trimDiskCache()
            common.warm_up(voice)
            if voice == "eng":
                threading.Thread(target=self._prefill, args=(voice,), daemon=True, name="mms-prefill").start()
        except Exception:
            log.error("mms: preload of %s failed" % voice, exc_info=True)

    def _reportDropped(self, voice, fe):
        n = len(fe.dropped)
        if n and self._reported.get(voice) != n:
            self._reported[voice] = n
            sample = ", ".join("U+%04X" % ord(c) for c in list(fe.dropped)[:25])
            log.info("MMS TTS: the %s voice does not know %d characters (%s)" % (voice, n, sample))

    # ---- cache on disk, so that words heard before are instant even after NVDA restarts
    def _diskPath(self, key):
        return os.path.join(common.CACHE, hashlib.sha1(repr(key).encode("utf-8")).hexdigest() + ".npy")

    def _diskGet(self, key):
        try:
            path = self._diskPath(key)
            if os.path.isfile(path):
                arr = self._np.load(path).astype("float32")
                os.utime(path, None)                       # remember that it was used recently
                return [arr]
        except Exception:
            log.debugWarning("MMS TTS: cache read failed", exc_info=True)
        return None

    def _diskPut(self, key, pieces):
        try:
            np = self._np
            wav = np.concatenate(pieces)
            if len(wav) < 0.3 * _RATE_HZ or len(wav) > 12 * _RATE_HZ:
                return
            os.makedirs(common.CACHE, exist_ok=True)
            tmp = self._diskPath(key) + ".tmp"
            with open(tmp, "wb") as f:
                np.save(f, wav.astype("float16"))
            os.replace(tmp, self._diskPath(key))
        except Exception:
            log.debugWarning("MMS TTS: cache write failed", exc_info=True)

    def _trimDiskCache(self, limit_mb=400):
        """Delete the least recently used cache files when the cache grows too big."""
        try:
            files = []
            for n in os.listdir(common.CACHE):
                p = os.path.join(common.CACHE, n)
                if n.endswith(".npy"):
                    st = os.stat(p)
                    files.append((st.st_mtime, st.st_size, p))
            total = sum(f[1] for f in files)
            for _, size, p in sorted(files):
                if total <= limit_mb * 1024 * 1024:
                    break
                os.remove(p)
                total -= size
        except Exception:
            pass

    def _feedFloat(self, wav, gain):
        np = self._np
        w = wav * gain
        a = np.abs(w)
        knee = 0.8
        w = np.where(a > knee, np.sign(w) * (knee + (1.0 - knee) * np.tanh((a - knee) / (1.0 - knee))), w)
        self._feed((np.clip(w, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())

    def _speakText(self, text, voice, P, gen, render_only=False):
        """Speak the text (or, with render_only, only prepare it in the cache). False = could not start.

        Pieces: the first is short (sound starts early); each next one is as long as can be calculated while the
        sound already queued plays, so nothing is cut in the middle. A computer that is slower than the speech
        waits a little before the first sound, and then speaks on without stopping."""
        from ._mms.mms_tts.frontend import take_piece
        from ._mms.mms_tts.vits import Cancelled
        from ._mms.mms_tts.audio import shorten_gaps
        np = self._np
        model, fe = self._load(voice)
        speed = 2.0 ** ((P["rate"] - 50) / 35.0)
        ratio = 2.0 ** ((P["pitch"] - 50) / 100.0)
        noise = min(1.2, max(0.05, 0.667 * P["var"] / 50.0))
        noise_w = min(1.2, max(0.05, 0.8 * P["var"] / 50.0))
        wgap = int(P.get("wgap", 40))
        max_gap = None if wgap >= 100 else 0.03 + 0.1 * (wgap / 50.0)
        gain = _BASE_GAIN.get(voice, 1.0) * (P["vol"] / 50.0) ** 2
        pause_scale = P["gap"] / 50.0
        if render_only:
            cancelled = lambda: self._stopPrefill or not self._alive
        else:
            cancelled = lambda: gen != self._gen
        rtf0 = self._rtf if self._rtf else 1.5
        est_total = len(text) * self._spc / speed
        need = 0.0 if rtf0 * 1.15 <= 1.0 else max(0.0, est_total * (1.0 - 1.0 / (rtf0 * 1.15)))
        held, made, started = [], 0.0, False

        def emit(kind, payload, secs):
            """Hand sound to the player; before the first sound it is held until enough is ready."""
            nonlocal made, started
            if render_only:
                return
            if started:
                (self._feedFloat(payload, gain) if kind == "f" else self._feed(payload))
                return
            held.append((kind, payload))
            made += secs
            queued = max(0.0, self._playEnd - time.time())        # sound of the earlier text is still playing
            if made + queued >= need:
                for k, pl in held:
                    (self._feedFloat(pl, gain) if k == "f" else self._feed(pl))
                del held[:]
                started = True

        rest, first = text, True
        while rest and not cancelled():
            queued = max(0.0, self._playEnd - time.time())
            if first and queued < 0.3:
                max_chars = 34
            else:
                lead = queued if started or first else made + queued
                max_chars = int(max(0.5, lead) * 0.85 / (max(0.15, self._rtf or 1.0) * self._spc / speed))
                max_chars = max(30, min(100, max_chars))
            piece, pause, rest = take_piece(rest, max_chars)
            first = False
            if not piece:
                continue
            ids = fe.ids(piece)
            if not render_only:
                self._reportDropped(voice, fe)
            if ids:
                key = (voice, tuple(ids), round(speed / ratio, 3), round(noise, 2), round(noise_w, 2),
                       round(ratio, 3), wgap)
                pieces = self._cache.get(key)
                if pieces is None:
                    pieces = self._diskGet(key)
                    if pieces is not None:
                        self._cache[key] = pieces
                try:
                    if pieces is not None:
                        self._cache.move_to_end(key)
                        for w in pieces:
                            if cancelled():
                                break
                            emit("f", w, len(w) / float(_RATE_HZ))
                    else:
                        if not self._computeLock.acquire(blocking=not render_only):
                            return False
                        try:
                            t0 = time.time()
                            z = model.plan(ids, speed / ratio, noise_scale=noise, noise_scale_duration=noise_w,
                                           cancel=cancelled)
                            processed = []
                            if z is not None:
                                total_s = z.shape[1] * 256 / float(_RATE_HZ)
                                for w in model.decode_stream(z, window=64, context=8, cancel=cancelled):
                                    if max_gap is not None:
                                        w = shorten_gaps(w, _RATE_HZ, max_gap, trim_edges=False)
                                    if abs(ratio - 1.0) > 0.01:
                                        n = max(2, int(len(w) / ratio))
                                        w = np.interp(np.linspace(0, len(w) - 1, n), np.arange(len(w)), w).astype(np.float32)
                                    processed.append(w)
                                    if not cancelled():
                                        emit("f", w, len(w) / float(_RATE_HZ))
                                seconds = total_s
                                if seconds > 0.3 and not cancelled():
                                    took = time.time() - t0
                                    if not render_only:
                                        r = took / seconds
                                        self._rtf = r if self._rtf is None else 0.6 * self._rtf + 0.4 * r
                                        self._spc = 0.7 * self._spc + 0.3 * (seconds * speed / max(1, len(piece)))
                                        log.info("MMS TTS: %.1f s of speech made in %.1f s" % (seconds, took))
                                if not cancelled():
                                    self._cache[key] = [np.concatenate(processed)] if processed else []
                                    self._diskPut(key, self._cache[key])
                                    while len(self._cache) > 40:
                                        self._cache.popitem(last=False)
                        finally:
                            self._computeLock.release()
                except Cancelled:
                    break
            if cancelled():
                break
            gap_ms = int(pause * pause_scale / max(0.6, speed ** 0.5))
            if gap_ms > 0:
                emit("r", self._silence(gap_ms), gap_ms / 1000.0)
        if held and not cancelled() and not render_only:
            for k, pl in held:
                (self._feedFloat(pl, gain) if k == "f" else self._feed(pl))
        return True

    # ---- background preparation of letters and common words (instant typing echo, menus, folders)
    _COMMON = ("a b c d e f g h i j k l m n o p q r s t u v w x y z 0 1 2 3 4 5 6 7 8 9 "
               "space enter tab escape shift control alt delete backspace home end page up down left right "
               "button edit list item menu window dialog link heading checked unchecked selected "
               "not selected expanded collapsed blank clickable disabled read only "
               "desktop documents downloads pictures music videos this PC network recycle bin "
               "start search apps settings taskbar clock volume close minimize maximize restore "
               "file folder open save cancel ok yes no apply help new copy paste cut undo redo "
               "name date size type tree view toolbar status bar tab control combo box check box "
               "radio button slider progress bar scroll document page table row column cell "
               "unavailable busy loading error warning information question text message").split()

    def _prefill(self, voice):
        try:
            marker = os.path.join(common.CACHE, "prefill_%s_%d.done" % (voice, self._variation))
            if os.path.isfile(marker):
                return
            time.sleep(20)                                     # let NVDA and the voice settle first
            for word in self._COMMON:
                while self._alive and (time.time() - self._lastSpeak < 8 or not self._q.empty()):
                    time.sleep(1.0)
                if not self._alive or voice != self._voice:
                    return
                P = {"rate": 50, "pitch": 50, "vol": 50, "var": self._variation, "gap": 50,
                     "wgap": self._wordgap}
                self._stopPrefill = False
                self._prefillBusy = True
                try:
                    done = self._speakText(word, voice, P, self._gen, render_only=True)
                finally:
                    self._prefillBusy = False
                time.sleep(0.2)
            os.makedirs(common.CACHE, exist_ok=True)
            with open(marker, "w") as f:
                f.write("1")
            log.info("MMS TTS: letters and common words are prepared for the %s voice" % voice)
        except Exception:
            log.error("mms: preparing common words failed", exc_info=True)
