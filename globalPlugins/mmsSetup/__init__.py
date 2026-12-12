# -*- coding: utf-8 -*-
"""MMS TTS voice manager: downloads numpy (if NVDA has none) and the voice models."""
import hashlib
import importlib
import json
import os
import shutil
import struct
import sys
import threading
import time
import urllib.request
import wave
import zipfile

import globalPluginHandler
import gui
import ui
import wx
from logHandler import log

from synthDrivers._mms import common

PYPI_URL = os.environ.get("MMS_PYPI_URL", "https://pypi.org/pypi/%s/json")
HF_URL = os.environ.get("MMS_HF_URL", "https://huggingface.co/facebook/mms-tts-%s/resolve/main/%s")
_UA = {"User-Agent": "NVDA-MMSTTS-setup"}
_DT = {"F32": "float32", "F16": "float16", "I64": "int64"}
_MUSIC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                      "synthDrivers", "_mms", "sounds", "download_music.wav")


def ort_ok():
    return common.import_onnxruntime() is not None


def numpy_ok():
    try:
        common.import_numpy()
        return True
    except Exception:
        log.debugWarning("MMS TTS: numpy is not available", exc_info=True)
        return False


# ----------------------------------------------------------------------- downloading
def _fetch(url, dest, report, cancel):
    """Download url to dest (via a .part file); report(fraction_of_this_file)."""
    resp = urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=60)
    total = int(resp.headers.get("Content-Length") or 0)
    got = 0
    part = dest + ".part"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(part, "wb") as f:
        while True:
            if cancel():
                raise RuntimeError("cancelled")
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total:
                report(got / float(total))
    if total and got != total:
        raise RuntimeError("the download was cut short (%d of %d bytes)" % (got, total))
    os.replace(part, dest)


def install_wheel(package, top_dirs, check, report, cancel, dest=None):
    """Download a Windows wheel of `package` from PyPI and unpack it into the add-on's lib folder."""
    with urllib.request.urlopen(urllib.request.Request(PYPI_URL % package, headers=_UA), timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    tag = "cp%d%d-cp%d%d-win_amd64" % (sys.version_info[0], sys.version_info[1],
                                        sys.version_info[0], sys.version_info[1])
    if struct.calcsize("P") != 8:
        raise RuntimeError("only 64-bit NVDA is supported")
    entry = next((f for f in data["urls"] if tag in f["filename"] and f["filename"].endswith(".whl")), None)
    if entry is None:
        raise RuntimeError("no %s build for %s was found on PyPI" % (package, tag))
    tmp = os.path.join(common.DATA, package + ".whl")
    _fetch(entry["url"], tmp, lambda f: report(0.9 * f), cancel)
    sha = hashlib.sha256()
    with open(tmp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    want = entry.get("digests", {}).get("sha256")
    if want and sha.hexdigest() != want:
        os.remove(tmp)
        raise RuntimeError("the %s download is corrupt, please try again" % package)
    dest = dest or common.LIB
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(tmp) as z:
        for n in z.namelist():
            if n.startswith(top_dirs):
                z.extract(n, dest)
    os.remove(tmp)
    importlib.invalidate_caches()
    report(1.0)
    if not check():
        raise RuntimeError("%s was downloaded but NVDA cannot load it (see the NVDA log)" % package)


def install_numpy(report, cancel):
    install_wheel("numpy", ("numpy/", "numpy.libs/"), numpy_ok, report, cancel)


_PACKAGE_FILE = os.path.join(common.DATA, "ort_package.txt")


def _set_ort_package(name):
    os.makedirs(common.DATA, exist_ok=True)
    with open(_PACKAGE_FILE, "w", encoding="utf-8") as f:
        f.write(name)


def install_onnxruntime(report, cancel):
    install_wheel("onnxruntime", ("onnxruntime/",), ort_ok, report, cancel)
    _set_ort_package("onnxruntime")
    with common._ENGINE_LOCK:                 # voices already in memory switch to the faster decoder
        common._ENGINES.clear()


def convert_safetensors(src, dst):
    """HF safetensors -> compact fp16 npz (weight norm folded, training-only parts dropped)."""
    np = common.import_numpy()
    with open(src, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in header.items():
            if k == "__metadata__" or k.startswith("posterior_encoder.") or k.startswith("embed_speaker"):
                continue
            s, e = v["data_offsets"]
            f.seek(base + s)
            out[k] = np.frombuffer(f.read(e - s), dtype=_DT[v["dtype"]]).reshape(v["shape"]).astype("float32")
    for gk in [k for k in out if k.endswith(".weight_g")]:
        b = gk[:-len(".weight_g")]
        g = out.pop(gk)
        v = out.pop(b + ".weight_v")
        norm = np.sqrt((v.reshape(v.shape[0], -1) ** 2).sum(1)).reshape(-1, *([1] * (v.ndim - 1)))
        out[b + ".weight"] = g * v / norm
    np.savez(dst, **{k: v.astype("float16") for k, v in out.items()})


API_LIST = os.environ.get("MMS_HF_LIST", "https://huggingface.co/api/models?author=facebook&search=mms-tts&limit=1000")


def fetch_catalog():
    """Download the list of all MMS TTS languages and keep a copy. Returns the codes (or None)."""
    codes = []
    url = API_LIST
    try:
        for _ in range(8):                                    # a few pages are enough for about 1100 languages
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read().decode("utf-8"))
                link = r.headers.get("Link", "")
            for m in data:
                mid = m.get("id") or m.get("modelId") or ""
                if mid.startswith("facebook/mms-tts-"):
                    codes.append(mid[len("facebook/mms-tts-"):])
            nxt = [p.split(";")[0].strip(" <>") for p in link.split(",") if 'rel="next"' in p]
            if not nxt:
                break
            url = nxt[0]
        codes = sorted(set(codes))
        if codes:
            os.makedirs(common.DATA, exist_ok=True)
            with open(common.CATALOG_FILE, "w", encoding="utf-8") as f:
                json.dump(codes, f)
            return codes
    except Exception:
        log.error("MMS TTS: the language list could not be loaded", exc_info=True)
    return None


def install_voice(code, report, cancel):
    os.makedirs(common.VOCAB, exist_ok=True)
    os.makedirs(common.MODELS, exist_ok=True)
    vocab_tmp = os.path.join(common.DATA, code + "_vocab.json")
    cfg_tmp = os.path.join(common.DATA, code + "_tokenizer.json")
    try:
        _fetch(HF_URL % (code, "tokenizer_config.json"), cfg_tmp, lambda f: None, cancel)
        with open(cfg_tmp, encoding="utf-8") as f:
            needs_uroman = bool(json.load(f).get("is_uroman"))
        os.remove(cfg_tmp)
    except Exception:
        needs_uroman = False
    if needs_uroman:
        raise RuntimeError("this language needs its text turned into Latin letters first (uroman), which this "
                           "add-on cannot do yet")
    _fetch(HF_URL % (code, "vocab.json"), vocab_tmp, lambda f: None, cancel)
    with open(vocab_tmp, encoding="utf-8") as f:
        vocab = json.load(f)
    os.remove(vocab_tmp)
    n = len(vocab)
    symbols = [None] * n
    for ch, i in vocab.items():
        symbols[i] = ch
    if any(s is None for s in symbols):
        raise RuntimeError("the vocabulary list is not valid")
    st = os.path.join(common.DATA, code + ".safetensors")
    _fetch(HF_URL % (code, "model.safetensors"), st, lambda f: report(0.85 * f), cancel)
    npz = os.path.join(common.MODELS, code + ".npz")
    convert_safetensors(st, npz + ".tmp.npz")
    report(0.97)
    os.remove(st)
    np = common.import_numpy()
    with np.load(npz + ".tmp.npz") as z:
        rows = z["text_encoder.embed_tokens.weight"].shape[0]
    if rows != n:
        os.remove(npz + ".tmp.npz")
        raise RuntimeError("the vocabulary (%d) does not match the model (%d)" % (n, rows))
    os.replace(npz + ".tmp.npz", npz)
    with open(os.path.join(common.VOCAB, code + ".txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(symbols) + "\n")
    report(1.0)


def run_download(codes, progress, cancel=lambda: False):
    """Download numpy and onnxruntime (if needed) and the given voices. progress(fraction, text).
    Returns a list of result lines."""
    names = dict(common.catalog())
    need_numpy = not numpy_ok()
    need_ort = not ort_ok()
    w_numpy = 0.05 if need_numpy else 0.0
    w_ort = 0.08 if need_ort else 0.0
    share = (1.0 - w_numpy - w_ort) / max(1, len(codes)) if codes else 0.0
    results = []
    done = 0.0
    if need_numpy:
        try:
            install_numpy(lambda f: progress(w_numpy * f, "Downloading numpy"), cancel)
            results.append("numpy: installed")
        except Exception as e:
            log.error("MMS TTS: numpy failed", exc_info=True)
            return ["numpy: FAILED (%s)" % e]
        done = w_numpy
    if need_ort:
        try:
            install_onnxruntime(lambda f, b=done: progress(b + w_ort * f, "Downloading the speed-up component"), cancel)
            results.append("onnxruntime (speed-up): installed")
        except Exception as e:                     # the voices still work, only slower
            log.error("MMS TTS: onnxruntime failed", exc_info=True)
            results.append("onnxruntime (speed-up): not installed (%s)" % e)
        done += w_ort
    for c in codes:
        label = names.get(c, c)
        base = done
        try:
            install_voice(c, lambda f, b=base, l=label: progress(b + share * f, "Downloading %s" % l), cancel)
            results.append("%s: ready" % label)
        except Exception as e:
            log.error("MMS TTS: %s failed" % label, exc_info=True)
            results.append("%s: FAILED (%s)" % (label, e))
        done += share
    progress(1.0, "Finished")
    return results


# ----------------------------------------------------------------------- background sound
class Background(object):
    """Music, beeps or nothing while the voices download."""

    def __init__(self, mode):
        self.mode = mode
        self.fraction = 0.0
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self.mode in ("music", "beep"):
            self._thread = threading.Thread(target=self._run, daemon=True, name="mms-sound")
            self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(3)

    def _run(self):
        try:
            if self.mode == "music":
                self._music()
            else:
                self._beep()
        except Exception:
            log.error("MMS TTS: background sound failed", exc_info=True)

    def _music(self):
        import nvwave
        with wave.open(_MUSIC, "rb") as w:
            rate = w.getframerate()
            data = w.readframes(w.getnframes())
        np = common.import_numpy() if numpy_ok() else None
        if np is not None:
            data = (np.frombuffer(data, dtype=np.int16) * 0.55).astype(np.int16).tobytes()
        try:
            dev = __import__("config").conf["audio"]["outputDevice"]
        except Exception:
            dev = None
        kw = dict(channels=1, samplesPerSec=rate, bitsPerSample=16, wantDucking=False)
        if dev is not None:
            kw["outputDevice"] = dev
        try:
            player = nvwave.WavePlayer(**kw)
        except TypeError:
            kw.pop("wantDucking", None)
            player = nvwave.WavePlayer(**kw)
        step = rate * 2            # one second per feed
        try:
            while not self._stop.is_set():
                for i in range(0, len(data), step):
                    if self._stop.is_set():
                        break
                    player.feed(data[i:i + step])
                    time.sleep(0.8)
        finally:
            try:
                player.stop()
                player.close()
            except Exception:
                pass

    def _beep(self):
        import tones
        while not self._stop.wait(2.0):
            tones.beep(int(440 + 660 * min(1.0, self.fraction)), 70)


# ----------------------------------------------------------------------- dialogs
class SoundChoiceDialog(wx.Dialog):
    """What should NVDA play while the voices download?"""

    def __init__(self, parent):
        super().__init__(parent, title="MMS TTS - sound while downloading")
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(wx.StaticText(self, label="While the voices download, play (press Space to check one):"),
                  0, wx.ALL, 8)
        self.music = wx.RadioButton(self, label="&Music", style=wx.RB_GROUP)
        self.beep = wx.RadioButton(self, label="&Beeps")
        self.none = wx.RadioButton(self, label="&No sound")
        self.music.SetValue(True)
        for r in (self.music, self.beep, self.none):
            sizer.Add(r, 0, wx.ALL, 4)
        btns = self.CreateStdDialogButtonSizer(wx.OK | wx.CANCEL)
        sizer.Add(btns, 0, wx.ALL | wx.ALIGN_RIGHT, 8)
        self.SetSizerAndFit(sizer)
        self.CenterOnScreen()

    def mode(self):
        return "music" if self.music.GetValue() else ("beep" if self.beep.GetValue() else "none")


class ProgressDialog(wx.Dialog):
    """Only a progress bar and one line of status; it closes itself when finished."""

    def __init__(self, parent):
        super().__init__(parent, title="Downloading voices", style=wx.CAPTION)
        sizer = wx.BoxSizer(wx.VERTICAL)
        self.status = wx.StaticText(self, label="Starting...")
        self.gauge = wx.Gauge(self, range=100, size=(360, 22))
        sizer.Add(self.status, 0, wx.ALL, 10)
        sizer.Add(self.gauge, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM | wx.EXPAND, 10)
        self.SetSizerAndFit(sizer)
        self.CenterOnScreen()
        self.Bind(wx.EVT_CLOSE, lambda e: None)          # cannot be closed before it finishes
        self._lastSpoken = -10

    def update(self, fraction, text):
        pct = int(max(0.0, min(1.0, fraction)) * 100)
        self.gauge.SetValue(pct)
        self.status.SetLabel("%s: %d percent" % (text, pct))
        if pct - self._lastSpoken >= 10 or pct == 100:
            self._lastSpoken = pct
            ui.message("%s, %d percent" % (text, pct))


class VoiceManager(wx.Dialog):
    """Search, then the list of languages -> Download / Delete."""

    def __init__(self, parent, plugin):
        super().__init__(parent, title="MMS TTS voices")
        self.plugin = plugin
        self.all = common.catalog()
        self.view = list(self.all)
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(wx.StaticText(self, label="&Search (type part of a language name or its code):"), 0, wx.ALL, 8)
        self.search = wx.TextCtrl(self)
        sizer.Add(self.search, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 8)
        sizer.Add(wx.StaticText(self, label="&Languages (%d):" % len(self.all)), 0, wx.LEFT | wx.TOP, 8)
        self.langList = wx.ListBox(self, choices=[], style=wx.LB_SINGLE)
        sizer.Add(self.langList, 1, wx.EXPAND | wx.ALL, 8)
        row = wx.BoxSizer(wx.HORIZONTAL)
        self.download = wx.Button(self, label="&Download")
        self.delete = wx.Button(self, label="D&elete voice")
        self.close = wx.Button(self, wx.ID_CANCEL, label="&Close")
        for b_ in (self.download, self.delete, self.close):
            row.Add(b_, 0, wx.ALL, 8)
        sizer.Add(row, 0, wx.ALIGN_RIGHT)
        self.SetSizerAndFit(sizer)
        self.SetMinSize((520, 560))
        self.CenterOnScreen()
        self.download.SetDefault()
        self.search.Bind(wx.EVT_TEXT, lambda e: self._onSearch())
        self.langList.Bind(wx.EVT_LISTBOX, lambda e: (self._updateButtons(), e.Skip()))
        self.download.Bind(wx.EVT_BUTTON, self._onDownload)
        self.delete.Bind(wx.EVT_BUTTON, self._onDelete)
        self._onSearch()

    def _have(self):
        return set(common.installed())

    def _onSearch(self, keep=None):
        q = self.search.GetValue().strip().lower()
        self.view = [(c, n) for c, n in self.all if not q or q in n.lower() or q in c]
        have = self._have()
        labels = ["%s (%s) - %s" % (n, c, "downloaded" if c in have else "not downloaded (about 145 MB)")
                  for c, n in self.view]
        self.langList.Set(labels)
        if self.view:
            codes = [c for c, _ in self.view]
            self.langList.SetSelection(codes.index(keep) if keep in codes else 0)
        self._updateButtons()

    def _selected(self):
        i = self.langList.GetSelection()
        return self.view[i] if 0 <= i < len(self.view) else None

    def _updateButtons(self):
        v = self._selected()
        self.delete.Show(bool(v) and v[0] in self._have())
        self.Layout()

    def _onDownload(self, evt):
        v = self._selected()
        if not v:
            return
        if v[0] in self._have():
            gui.messageBox("This voice is already downloaded.", "MMS TTS", wx.OK | wx.ICON_INFORMATION)
            return
        dlg = SoundChoiceDialog(self)
        if dlg.ShowModal() != wx.ID_OK:
            dlg.Destroy()
            return
        mode = dlg.mode()
        dlg.Destroy()
        self.plugin.download([v[0]], mode, self)
        self._onSearch(keep=v[0])
        self.langList.SetFocus()

    def _onDelete(self, evt):
        v = self._selected()
        if not v or v[0] not in self._have():
            return
        code, name = v
        if gui.messageBox("Do you want to delete the %s voice?" % name, "Delete voice",
                          wx.YES_NO | wx.ICON_QUESTION) != wx.YES:
            return
        for path in (os.path.join(common.MODELS, code + ".npz"),
                     os.path.join(common.MODELS, code + ".decoder.onnx"),
                     os.path.join(common.MODELS, code + ".decoder16.onnx"),
                     os.path.join(common.VOCAB, code + ".txt")):
            try:
                os.remove(path)
            except OSError:
                pass
        ui.message("%s voice deleted" % name)
        self._onSearch(keep=code)
        self.langList.SetFocus()


class TextToAudioDialog(wx.Dialog):
    """Paste or type a text, choose the language, and save it as an audio file in the Downloads folder."""

    def __init__(self, parent):
        super().__init__(parent, title="MMS TTS - text to audio")
        self.codes = common.installed()
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(wx.StaticText(self, label="&Text (paste it here):"), 0, wx.ALL, 8)
        self.text = wx.TextCtrl(self, style=wx.TE_MULTILINE, size=(520, 240))
        sizer.Add(self.text, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 8)
        sizer.Add(wx.StaticText(self, label="&Language (voice):"), 0, wx.LEFT | wx.TOP, 8)
        self.voice = wx.Choice(self, choices=["%s (%s)" % (common.voice_name(c), c) for c in self.codes])
        last = common.get_last_voice()
        self.voice.SetSelection(self.codes.index(last) if last in self.codes else 0)
        sizer.Add(self.voice, 0, wx.EXPAND | wx.ALL, 8)
        sizer.Add(wx.StaticText(self, label="S&peed (50 = normal):"), 0, wx.LEFT, 8)
        self.speed = wx.Slider(self, value=50, minValue=0, maxValue=100)
        sizer.Add(self.speed, 0, wx.EXPAND | wx.ALL, 8)
        sizer.Add(wx.StaticText(self, label="Save in &folder (empty: your Downloads folder):"), 0, wx.LEFT, 8)
        folderRow = wx.BoxSizer(wx.HORIZONTAL)
        self.folder = wx.TextCtrl(self)
        self.browse = wx.Button(self, label="&Browse...")
        folderRow.Add(self.folder, 1, wx.EXPAND | wx.RIGHT, 6)
        folderRow.Add(self.browse, 0)
        sizer.Add(folderRow, 0, wx.EXPAND | wx.ALL, 8)
        self.browse.Bind(wx.EVT_BUTTON, self._onBrowse)
        row = wx.BoxSizer(wx.HORIZONTAL)
        self.save = wx.Button(self, label="&Save as audio file")
        self.close = wx.Button(self, wx.ID_CANCEL, label="&Close")
        row.Add(self.save, 0, wx.ALL, 8)
        row.Add(self.close, 0, wx.ALL, 8)
        sizer.Add(row, 0, wx.ALIGN_RIGHT)
        self.SetSizerAndFit(sizer)
        self.CenterOnScreen()
        self.save.SetDefault()
        self.save.Bind(wx.EVT_BUTTON, self._onSave)

    def _onBrowse(self, evt):
        dlg = wx.DirDialog(self, "Choose the folder for the audio file", defaultPath=self.folder.GetValue() or "")
        if dlg.ShowModal() == wx.ID_OK:
            self.folder.SetValue(dlg.GetPath())
        dlg.Destroy()

    def _onSave(self, evt):
        from synthDrivers._mms import render
        text = self.text.GetValue().strip()
        if not text:
            gui.messageBox("There is no text.", "MMS TTS - text to audio", wx.OK | wx.ICON_INFORMATION)
            return
        if not self.codes:
            gui.messageBox("Download a voice first (Voice manager).", "MMS TTS - text to audio",
                           wx.OK | wx.ICON_INFORMATION)
            return
        voice = self.codes[max(0, self.voice.GetSelection())]
        speed = self.speed.GetValue()
        progress = ProgressDialog(self)
        result = []

        def report(f):
            wx.CallAfter(progress.update, f, "Making the audio")

        def worker():
            try:
                folder = self.folder.GetValue().strip()
                if folder and not os.path.isdir(folder):
                    folder = ""
                result.append(render.render_to_wav(text, voice, speed, report, out_dir=folder or None))
            except Exception as ex:
                log.error("MMS TTS text to audio failed", exc_info=True)
                result.append(ex)
            finally:
                wx.CallAfter(progress.EndModal, wx.ID_OK)

        threading.Thread(target=worker, daemon=True, name="mms-render").start()
        progress.ShowModal()
        progress.Destroy()
        if result and not isinstance(result[0], Exception):
            gui.messageBox("Saved: %s" % result[0], "MMS TTS - text to audio", wx.OK | wx.ICON_INFORMATION)
        else:
            gui.messageBox("It failed: %s" % (result[0] if result else "unknown error"),
                           "MMS TTS - text to audio", wx.OK | wx.ICON_ERROR)


class GlobalPlugin(globalPluginHandler.GlobalPlugin):
    def __init__(self):
        super().__init__()
        self._busy = False
        self._manager = None
        tools = gui.mainFrame.sysTrayIcon.toolsMenu
        self._menu = wx.Menu()
        itemVoices = self._menu.Append(wx.ID_ANY, "Voice manager...")
        itemAudio = self._menu.Append(wx.ID_ANY, "Text to audio...")
        self._item = tools.AppendSubMenu(self._menu, "MMS TTS settings")
        gui.mainFrame.sysTrayIcon.Bind(wx.EVT_MENU, self._onMenu, itemVoices)
        gui.mainFrame.sysTrayIcon.Bind(wx.EVT_MENU, self._onAudio, itemAudio)

        wx.CallLater(7000, self._startupCheck)
        threading.Thread(target=self._preloadEngine, daemon=True, name="mms-preload").start()

    def terminate(self):
        try:
            gui.mainFrame.sysTrayIcon.toolsMenu.Remove(self._item)
        except Exception:
            pass
        super().terminate()

    def _preloadEngine(self):
        """Get the voice ready as soon as NVDA starts, before the synthesizer is even chosen."""
        try:
            time.sleep(3)
            try:                                              # keep NVDA responsive while loading
                import ctypes
                k = ctypes.windll.kernel32
                k.SetThreadPriority(k.GetCurrentThread(), -1)
            except Exception:
                pass
            have = common.installed()
            if not have or not numpy_ok():
                return
            voice = common.get_last_voice() or ("eng" if "eng" in have else have[0])
            t0 = time.time()
            common.warm_up(voice)
            log.info("MMS TTS: the %s voice was made ready in %.1f s" % (voice, time.time() - t0))
        except Exception:
            log.error("MMS TTS: preparing the voice failed", exc_info=True)

    def _startupCheck(self):
        try:
            if self._busy or self._manager:
                return
            if not numpy_ok() or not common.installed():
                answer = gui.messageBox(
                    "MMS TTS needs voices from the internet. Open the voice manager now?",
                    "MMS TTS", wx.YES_NO | wx.ICON_QUESTION)
                if answer == wx.YES:
                    self._openManager()
            elif not ort_ok() and not os.path.isfile(os.path.join(common.DATA, "speedup_declined")):
                answer = gui.messageBox(
                    "MMS TTS can run several times faster with a small extra component "
                    "(onnxruntime, about 12 MB, from the internet). Download it now?",
                    "MMS TTS", wx.YES_NO | wx.ICON_QUESTION)
                if answer == wx.YES:
                    self.download([], "none", None)
                else:
                    with open(os.path.join(common.DATA, "speedup_declined"), "w") as f:
                        f.write("1")
        except Exception:
            log.error("MMS TTS: startup check failed", exc_info=True)

    def _onMenu(self, evt):
        self._openManager()

    def _onAudio(self, evt):
        if self._busy or self._manager:
            return
        self._busy = True
        try:
            try:
                gui.mainFrame.prePopup()
            except Exception:
                pass
            dlg = TextToAudioDialog(gui.mainFrame)
            dlg.ShowModal()
            dlg.Destroy()
            try:
                gui.mainFrame.postPopup()
            except Exception:
                pass
        finally:
            self._busy = False

    def _openManager(self):
        if self._busy or self._manager:
            return
        try:
            gui.mainFrame.prePopup()
        except Exception:
            pass
        ui.message("Loading the language list")
        fetch_catalog()
        self._manager = VoiceManager(gui.mainFrame, self)
        self._manager.ShowModal()
        self._manager.Destroy()
        self._manager = None
        try:
            gui.mainFrame.postPopup()
        except Exception:
            pass

    def download(self, codes, mode, manager):
        if self._busy:
            return
        self._busy = True
        progress = ProgressDialog(manager or gui.mainFrame)
        bg = Background(mode)
        results = []

        def report(fraction, text):
            bg.fraction = fraction
            wx.CallAfter(progress.update, fraction, text)

        def worker():
            try:
                results.extend(run_download(codes, report))
            except Exception as e:
                log.error("MMS TTS: download failed", exc_info=True)
                results.append("FAILED (%s)" % e)
            finally:
                bg.stop()
                wx.CallAfter(progress.EndModal, wx.ID_OK)

        bg.start()
        threading.Thread(target=worker, daemon=True, name="mms-download").start()
        progress.ShowModal()
        progress.Destroy()
        self._busy = False
        ok = any(r.endswith("ready") or r.endswith("installed") for r in results)
        text = "\n".join(results)
        if ok:
            gui.messageBox(text + "\n\nYou can now choose MMS TTS in the NVDA speech settings. "
                           "The voice you use does not change by itself.",
                           "MMS TTS", wx.OK | wx.ICON_INFORMATION)
        else:
            gui.messageBox(text, "MMS TTS", wx.OK | wx.ICON_ERROR)
