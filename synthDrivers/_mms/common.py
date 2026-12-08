# -*- coding: utf-8 -*-
"""Paths and helpers shared by the MMS TTS synthesizer and its setup plugin."""
import os
import sys

# id -> (display name, NVDA language code, Hugging Face model name)
VOICES = [
    ("eng", "English", "en_US"),
    ("mal", "Malayalam", "ml_IN"),
    ("hin", "Hindi", "hi_IN"),
    ("ara", "Arabic", "ar"),
    ("rus", "Russian", "ru_RU"),
    ("ukr", "Ukrainian", "uk_UA"),
    ("fas", "Persian", "fa_IR"),
]


# display names of the languages (MMS has about 1100; the others are shown by their code and can be found by it)
NAMES = dict(
    eng="English", mal="Malayalam", hin="Hindi", ara="Arabic", rus="Russian", ukr="Ukrainian", fas="Persian",
    tam="Tamil", tel="Telugu", kan="Kannada", mar="Marathi", ben="Bengali", guj="Gujarati", pan="Punjabi",
    urd="Urdu", nep="Nepali", sin="Sinhala", ory="Odia", asm="Assamese", san="Sanskrit", deu="German",
    fra="French", spa="Spanish", por="Portuguese", ita="Italian", nld="Dutch", pol="Polish", ces="Czech",
    slk="Slovak", slv="Slovenian", hrv="Croatian", srp="Serbian", bul="Bulgarian", ron="Romanian", hun="Hungarian",
    ell="Greek", tur="Turkish", heb="Hebrew", swe="Swedish", nor="Norwegian", dan="Danish", fin="Finnish",
    est="Estonian", lav="Latvian", lit="Lithuanian", bel="Belarusian", kat="Georgian", hye="Armenian",
    azj="Azerbaijani", uzb="Uzbek", kaz="Kazakh", kir="Kyrgyz", tgk="Tajik", mon="Mongolian", cmn="Chinese",
    yue="Cantonese", jpn="Japanese", kor="Korean", vie="Vietnamese", tha="Thai", khm="Khmer", lao="Lao",
    mya="Burmese", ind="Indonesian", zlm="Malay", jav="Javanese", sun="Sundanese", tgl="Tagalog", ceb="Cebuano",
    swh="Swahili", amh="Amharic", hau="Hausa", yor="Yoruba", ibo="Igbo", zul="Zulu", xho="Xhosa", sna="Shona",
    som="Somali", kin="Kinyarwanda", lug="Luganda", orm="Oromo", tir="Tigrinya", afr="Afrikaans", mlg="Malagasy",
    hat="Haitian Creole", que="Quechua", grn="Guarani", gle="Irish", cym="Welsh", eus="Basque", cat="Catalan",
    glg="Galician", isl="Icelandic", mlt="Maltese", sqi="Albanian", mkd="Macedonian", bos="Bosnian", ltz="Luxembourgish",
    pus="Pashto", kur="Kurdish", snd="Sindhi", tat="Tatar", bak="Bashkir", chv="Chuvash", ewe="Ewe", twi="Twi",
    wol="Wolof", lin="Lingala", kmr="Kurdish (Kurmanji)", ckb="Kurdish (Sorani)", dyu="Dyula", bam="Bambara",
)
# NVDA language codes of the first seven voices (the others use their MMS code)
_NVDA = dict(eng="en_US", mal="ml_IN", hin="hi_IN", ara="ar", rus="ru_RU", ukr="uk_UA", fas="fa_IR")


def catalog():
    """[(code, name)] of all MMS languages (the saved list from the internet, or the first seven)."""
    try:
        import json
        with open(CATALOG_FILE, encoding="utf-8") as f:
            data = json.load(f)
        if data:
            return [(c, NAMES.get(c, c)) for c in data]
    except Exception:
        pass
    return [(c, n) for c, n, _ in VOICES]


def voice_name(code):
    return NAMES.get(code, code)


def voice_lang(code):
    return _NVDA.get(code, code)


def data_dir():
    try:
        import globalVars
        base = globalVars.appArgs.configPath
    except Exception:
        base = os.path.expanduser("~")
    return os.path.join(base, "MMSTTS")


DATA = data_dir()
MODELS = os.path.join(DATA, "models")
VOCAB = os.path.join(DATA, "vocab")
LIB = os.path.join(DATA, "lib")
CACHE = os.path.join(DATA, "cache")
CATALOG_FILE = os.path.join(DATA, "catalog.json")


def installed():
    """Codes of the downloaded voices."""
    out = []
    try:
        for n in sorted(os.listdir(MODELS)):
            if n.endswith(".npz") and not n.endswith(".tmp.npz"):
                c = n[:-4]
                if os.path.isfile(os.path.join(VOCAB, c + ".txt")):
                    out.append(c)
    except OSError:
        pass
    return out


def _limit_threads():
    """numpy's maths library gets one thread: the heavy work is done by onnxruntime, and several
    thread pools fighting for the same cores (or another add-on's copy of numpy) cause trouble."""
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")


def import_onnxruntime():
    """onnxruntime (optional, makes the voices several times faster) or None."""
    try:
        import numpy  # noqa: F401  (also puts the lib folder on the path)
        import_numpy()
        try:
            import onnxruntime
            return onnxruntime
        except ImportError:
            if LIB not in sys.path:
                sys.path.insert(0, LIB)
            import importlib
            importlib.invalidate_caches()
            import onnxruntime
            return onnxruntime
    except Exception:
        return None


_NUMPY_NOTED = []


def _note_numpy(numpy):
    if _NUMPY_NOTED:
        return
    _NUMPY_NOTED.append(1)
    where = os.path.dirname(getattr(numpy, "__file__", "") or "")
    own = os.path.normcase(LIB) in os.path.normcase(where)
    _log("numpy %s is used from %s%s" % (numpy.__version__, where,
                                         "" if own else " (it belongs to another add-on, not to this one)"))


def import_numpy():
    _limit_threads()
    if "numpy" not in sys.modules and os.path.isdir(os.path.join(LIB, "numpy")):
        if LIB in sys.path:
            sys.path.remove(LIB)
        sys.path.insert(0, LIB)                 # our own copy first, never another add-on's
    try:
        import numpy
    except ImportError:
        if LIB not in sys.path:
            sys.path.insert(0, LIB)
        import importlib
        importlib.invalidate_caches()
        import numpy
    _note_numpy(numpy)
    return numpy


# ----------------------------------------------------------------------- engines kept in memory
import threading as _threading
from collections import OrderedDict as _OD

_ENGINES = _OD()                       # voice -> (model, frontend); at most two are kept
_ENGINE_LOCK = _threading.Lock()
_LAST = os.path.join(DATA, "last_voice.txt")


def get_last_voice():
    try:
        with open(_LAST, encoding="utf-8") as f:
            v = f.read().strip()
        return v if v in installed() else None
    except OSError:
        return None


def set_last_voice(voice):
    try:
        os.makedirs(DATA, exist_ok=True)
        with open(_LAST, "w", encoding="utf-8") as f:
            f.write(voice)
    except OSError:
        pass


def _attach_onnx(model, voice):
    """Make the decoder run in onnxruntime if it is installed; otherwise numpy is used."""
    guard = os.path.join(DATA, "ort_attempt.txt")
    try:
        tries = int(open(guard).read().strip()) if os.path.isfile(guard) else 0
    except (OSError, ValueError):
        tries = 0
    if tries >= 2:
        import time as _t
        try:
            fresh = _t.time() - os.path.getmtime(guard) < 600
        except OSError:
            fresh = False
        if fresh:
            _log("onnxruntime is skipped this time because NVDA crashed twice while loading it a moment ago")
            return
        tries = 0                                    # the crashes are old: try again
    try:
        os.makedirs(DATA, exist_ok=True)
        with open(guard, "w") as f:
            f.write(str(tries + 1))                  # if NVDA crashes now, the next start knows
    except OSError:
        pass
    try:
        ort = import_onnxruntime()
        if ort is None:
            os.remove(guard) if os.path.isfile(guard) else None
            return
        path = os.path.join(MODELS, voice + ".decoder16.onnx")
        old = os.path.join(MODELS, voice + ".decoder.onnx")
        if os.path.isfile(old):
            try:
                os.remove(old)                         # the old, twice as big file
            except OSError:
                pass
        if not os.path.isfile(path):
            from .mms_tts.onnx_decoder import build_decoder
            data = build_decoder(model.w)
            tmp = path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(8, (os.cpu_count() or 2) - 1))
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = False
        opts.log_severity_level = 3
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")   # idle threads sleep
        session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        model.attach_onnx(session)
        _log("onnxruntime is used for the %s voice" % voice)
        try:
            os.remove(guard)
        except OSError:
            pass
    except Exception as e:
        model.ort = None
        _log("onnxruntime could not be used for the %s voice, numpy is used instead (%s)" % (voice, e))
        try:
            os.remove(guard)
        except OSError:
            pass


def _log(text):
    try:
        from logHandler import log
        log.info("MMS TTS: " + text)
    except Exception:
        pass


def load_engine(voice):
    """Load (or return the already loaded) model and text front end of a voice.
    NVDA's startup plugin calls this too, so the voice is ready before the synthesizer is chosen."""
    with _ENGINE_LOCK:
        eng = _ENGINES.get(voice)
        if eng is None:
            np = import_numpy()
            from .mms_tts.vits import Vits
            from .mms_tts.frontend import Frontend
            with np.load(os.path.join(MODELS, voice + ".npz")) as z:
                model = Vits({k: z[k] for k in z.files})
            with open(os.path.join(VOCAB, voice + ".txt"), encoding="utf-8") as f:
                lines = f.read().split("\n")
            if lines and lines[-1] == "":
                lines.pop()
            _attach_onnx(model, voice)
            eng = _ENGINES[voice] = (model, Frontend(voice, lines))
            while len(_ENGINES) > 2:
                _ENGINES.popitem(last=False)
        else:
            _ENGINES.move_to_end(voice)
        return eng


def warm_up(voice):
    """Run a tiny synthesis so that the first real sentence does not pay for start-up work."""
    model, _ = load_engine(voice)
    z = model.plan([0, 1, 0, 2, 0], 1.0)
    if z is not None:
        for _ in model.decode_stream(z):
            break


def abort_running():
    """Make an onnxruntime call that is running right now return immediately (used when NVDA cancels)."""
    for model, _ in list(_ENGINES.values()):
        try:
            model.abort()
        except Exception:
            pass
