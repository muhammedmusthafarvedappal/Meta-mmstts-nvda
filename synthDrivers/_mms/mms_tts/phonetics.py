# -*- coding: utf-8 -*-
"""English (Latin) words inside Malayalam, Hindi, Russian and Ukrainian text.

eSpeak NG turns an English word into IPA sounds; here the sounds are written with the letters of
the voice's own script, so that the voice reads the word with its own accent instead of skipping it."""
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ESPEAK_BIN = os.path.join(os.path.dirname(HERE), "espeak", "bin")
ESPEAK_EXE = os.path.join(ESPEAK_BIN, "espeak-ng.exe")
_RUNTIME = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "concrt140.dll")
_prepared = []
_cache = {}


def _prepare_runtime():
    if _prepared or os.name != "nt":
        return
    _prepared.append(1)
    dirs = []
    try:
        import globalVars
        dirs.append(getattr(globalVars, "appDir", ""))
    except Exception:
        pass
    dirs += [os.path.dirname(sys.executable), sys.exec_prefix]
    for name in _RUNTIME:
        target = os.path.join(ESPEAK_BIN, name)
        if os.path.isfile(target):
            continue
        for d in dirs:
            src = os.path.join(d, name) if d else ""
            if src and os.path.isfile(src):
                try:
                    shutil.copy2(src, target)
                except Exception:
                    pass
                break


def english_ipa(words):
    """{word: IPA} for the given English words (one eSpeak NG call for all of them)."""
    todo = [w for w in dict.fromkeys(words) if w not in _cache]
    if todo:
        out_lines = []
        try:
            _prepare_runtime()
            si = None
            flags = 0
            if os.name == "nt":
                si = subprocess.STARTUPINFO()
                si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                si.wShowWindow = 0
                flags = 0x08000000
            env = dict(os.environ)
            env["PATH"] = ESPEAK_BIN + os.pathsep + env.get("PATH", "")
            proc = subprocess.run([ESPEAK_EXE, "--path=" + ESPEAK_BIN, "-q", "--ipa", "-v", "en-us", "--stdin"],
                                  input=("\n".join(todo) + "\n").encode("utf-8"), stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, env=env, startupinfo=si, creationflags=flags, timeout=20)
            out_lines = [l.strip() for l in proc.stdout.decode("utf-8", errors="replace").replace("\r", "").split("\n")
                         if l.strip()]
        except Exception:
            out_lines = []
        if len(out_lines) == len(todo):
            for w, l in zip(todo, out_lines):
                _cache[w] = l
        else:                                              # lines do not match: do not trust them
            for w in todo:
                _cache[w] = ""
    return {w: _cache.get(w, "") for w in words}


# ----------------------------------------------------------------------- IPA -> script
_VOWELS2 = ("eɪ", "aɪ", "ɔɪ", "oʊ", "əʊ", "aʊ", "ɪə", "eə", "ʊə")
_VOWELS1 = "ɪɛæɑɒɔʊʌəɐɜɚɝieaouyɨ"
_CONS2 = ("tʃ", "dʒ")
_CONS1 = "pbtdkgfvθðszʃʒhmnŋlɫrɹɾjwxʔɡɲ"
_IGNORE = set("ˈˌʰʲˑ̩̃̈ˠ͡‿ ̯̥")

# vowel -> (independent letter, sign after a consonant)
_MAL_V = {"ə": ("അ", ""), "ɐ": ("അ", ""), "ʌ": ("അ", ""), "a": ("ആ", "ാ"), "ɑ": ("ആ", "ാ"), "ɑː": ("ആ", "ാ"),
          "aː": ("ആ", "ാ"), "æ": ("ആ", "ാ"), "ɪ": ("ഇ", "ി"), "i": ("ഇ", "ി"), "iː": ("ഈ", "ീ"),
          "ɛ": ("എ", "െ"), "e": ("എ", "െ"), "eɪ": ("ഏ", "േ"), "eː": ("ഏ", "േ"), "ɒ": ("ഒ", "ൊ"), "ɔ": ("ഒ", "ൊ"),
          "ɔː": ("ഓ", "ോ"), "oː": ("ഓ", "ോ"), "oʊ": ("ഓ", "ോ"), "əʊ": ("ഓ", "ോ"), "o": ("ഓ", "ോ"),
          "ʊ": ("ഉ", "ു"), "u": ("ഉ", "ു"), "uː": ("ഊ", "ൂ"), "aɪ": ("ഐ", "ൈ"), "aʊ": ("ഔ", "ൗ"),
          "ɔɪ": ("ഓ", "ോ"), "ɜː": ("അ", ""), "ɜ": ("അ", ""), "ɚ": ("അ", ""), "ɝ": ("അ", ""),
          "ɪə": ("ഇ", "ി"), "eə": ("എ", "െ"), "ʊə": ("ഉ", "ു"), "y": ("ഇ", "ി"), "ɨ": ("ഇ", "ി")}
_MAL_C = {"p": "പ", "b": "ബ", "t": "ട", "d": "ഡ", "k": "ക", "g": "ഗ", "ɡ": "ഗ", "f": "ഫ", "v": "വ", "θ": "ത",
          "ð": "ദ", "s": "സ", "z": "സ", "ʃ": "ഷ", "ʒ": "ഷ", "h": "ഹ", "m": "മ", "n": "ന", "ŋ": "ങ", "l": "ല",
          "ɫ": "ല", "r": "ര", "ɹ": "ര", "ɾ": "ട", "j": "യ", "w": "വ", "x": "ഖ", "tʃ": "ച", "dʒ": "ജ", "ɲ": "ഞ"}
_MAL_FINAL = {"n": "ൻ", "l": "ൽ", "ɫ": "ൽ", "r": "ർ", "ɹ": "ർ", "ɾ": "ർ"}
_HI_V = {"ə": ("अ", ""), "ɐ": ("अ", ""), "ʌ": ("अ", ""), "a": ("आ", "ा"), "ɑ": ("आ", "ा"), "ɑː": ("आ", "ा"),
         "aː": ("आ", "ा"), "æ": ("ऐ", "ै"), "ɪ": ("इ", "ि"), "i": ("इ", "ि"), "iː": ("ई", "ी"), "ɛ": ("ए", "े"),
         "e": ("ए", "े"), "eɪ": ("ए", "े"), "eː": ("ए", "े"), "ɒ": ("ऑ", "ॉ"), "ɔ": ("ऑ", "ॉ"), "ɔː": ("ओ", "ो"),
         "oː": ("ओ", "ो"), "oʊ": ("ओ", "ो"), "əʊ": ("ओ", "ो"), "o": ("ओ", "ो"), "ʊ": ("उ", "ु"), "u": ("उ", "ु"),
         "uː": ("ऊ", "ू"), "aɪ": ("ऐ", "ै"), "aʊ": ("औ", "ौ"), "ɔɪ": ("ओ", "ो"), "ɜː": ("अ", ""), "ɜ": ("अ", ""),
         "ɚ": ("अ", ""), "ɝ": ("अ", ""), "ɪə": ("इ", "ि"), "eə": ("ए", "े"), "ʊə": ("उ", "ु"), "y": ("इ", "ि"),
         "ɨ": ("इ", "ि")}
_HI_C = {"p": "प", "b": "ब", "t": "ट", "d": "ड", "k": "क", "g": "ग", "ɡ": "ग", "f": "फ़", "v": "व", "θ": "थ", "ð": "द",
         "s": "स", "z": "ज़", "ʃ": "श", "ʒ": "झ", "h": "ह", "m": "म", "n": "न", "ŋ": "ङ", "l": "ल", "ɫ": "ल",
         "r": "र", "ɹ": "र", "ɾ": "ट", "j": "य", "w": "व", "x": "ख़", "tʃ": "च", "dʒ": "ज", "ɲ": "ञ"}


def _tokens(ipa):
    out, i = [], 0
    while i < len(ipa):
        ch = ipa[i]
        if ch in _IGNORE:
            i += 1
            continue
        two = ipa[i:i + 2]
        if two in _VOWELS2:
            out.append(("V", two))
            i += 2
        elif two in _CONS2:
            out.append(("C", two))
            i += 2
        elif ch in _VOWELS1:
            v = ch
            if i + 1 < len(ipa) and ipa[i + 1] == "ː":
                v += "ː"
                i += 1
            out.append(("V", v))
            i += 1
        elif ch in _CONS1:
            out.append(("C", ch))
            i += 1
        elif ch == "ː":
            i += 1
        else:
            i += 1
    return out


def _indic(ipa, vowels, cons, virama, finals):
    out, prev_c = [], False
    toks = _tokens(ipa)
    for n, (kind, t) in enumerate(toks):
        last = n == len(toks) - 1
        if kind == "V":
            ind, sign = vowels.get(t, vowels.get(t[0], ("അ", "")))
            if t in ("ɜː", "ɜ", "ɚ", "ɝ"):
                out.append(sign if prev_c else ind)
                out.append(finals.get("r", cons.get("r", "")) if finals else cons.get("r", ""))
                prev_c = False
                continue
            out.append(sign if prev_c else ind)
            prev_c = False
        else:
            letter = cons.get(t)
            if not letter:
                continue
            if prev_c:
                out.append(virama)
            if last and finals and t in finals:
                out.append(finals[t])
                prev_c = False
                continue
            out.append(letter)
            prev_c = True
    if prev_c and virama and finals is not None:            # a consonant at the end of the word
        out.append(virama)
    return "".join(out)


_CYR_C = {"p": "п", "b": "б", "t": "т", "d": "д", "k": "к", "g": "г", "ɡ": "г", "f": "ф", "v": "в", "θ": "с", "ð": "з",
          "s": "с", "z": "з", "ʃ": "ш", "ʒ": "ж", "h": "х", "m": "м", "n": "н", "ŋ": "нг", "l": "л", "ɫ": "л",
          "r": "р", "ɹ": "р", "ɾ": "т", "j": "й", "w": "в", "x": "х", "tʃ": "ч", "dʒ": "дж", "ɲ": "нь"}
_CYR_V = {"ə": "а", "ɐ": "а", "ʌ": "а", "a": "а", "ɑ": "а", "ɑː": "а", "aː": "а", "æ": "э", "ɪ": "и", "i": "и",
          "iː": "и", "ɛ": "е", "e": "е", "eɪ": "ей", "eː": "е", "ɒ": "о", "ɔ": "о", "ɔː": "о", "oː": "о",
          "oʊ": "оу", "əʊ": "оу", "o": "о", "ʊ": "у", "u": "у", "uː": "у", "aɪ": "ай", "aʊ": "ау", "ɔɪ": "ой",
          "ɜː": "ер", "ɜ": "ер", "ɚ": "ер", "ɝ": "ер", "ɪə": "иэ", "eə": "еа", "ʊə": "уэ", "y": "и", "ɨ": "ы"}


def ipa_to_script(ipa, lang):
    """One English word's IPA written in the script of the voice (lang: mal, hin, rus, ukr)."""
    if lang == "mal":
        return _indic(ipa, _MAL_V, _MAL_C, "്", _MAL_FINAL)
    if lang == "hin":
        return _indic(ipa, _HI_V, _HI_C, "्", None)
    if lang in ("rus", "ukr"):
        out = []
        for kind, t in _tokens(ipa):
            out.append((_CYR_C if kind == "C" else _CYR_V).get(t, ""))
        return "".join(out)
    return ""


_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z'\u2019\-]*")


def convert_latin_words(text, lang):
    """Replace every Latin word of the text by its English sound in the voice's own script.
    Returns None when eSpeak NG is not usable (the caller then keeps its simple letter rules)."""
    words = _LATIN_WORD.findall(text)
    if not words:
        return text
    ipa = english_ipa([w.replace("\u2019", "'") for w in words])
    if not any(ipa.values()):
        return None

    def sub(m):
        w = m.group(0).replace("\u2019", "'")
        script = ipa_to_script(ipa.get(w, ""), lang)
        return script if script else m.group(0)

    return _LATIN_WORD.sub(sub, text)
