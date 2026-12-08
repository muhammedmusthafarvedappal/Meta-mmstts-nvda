# -*- coding: utf-8 -*-
"""Text normalisation and tokenisation for the MMS-TTS models."""
import re
import unicodedata

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALE = ["", "thousand", "million", "billion", "trillion"]

DIGITS = {
    "eng": _ONES[:10],
    "hin": "शून्य एक दो तीन चार पाँच छह सात आठ नौ".split(),
    "rus": "ноль один два три четыре пять шесть семь восемь девять".split(),
    "ukr": "нуль один два три чотири п'ять шість сім вісім дев'ять".split(),
    "mal": "പൂജ്യം ഒന്ന് രണ്ട് മൂന്ന് നാല് അഞ്ച് ആറ് ഏഴ് എട്ട് ഒമ്പത്".split(),
    "fas": "صفر یک دو سه چهار پنج شش هفت هشت نه".split(),
    "ara": "صفر واحد اثنان ثلاثة أربعة خمسة ستة سبعة ثمانية تسعة".split(),
}


def _below1000(n):
    out = []
    if n >= 100:
        out += [_ONES[n // 100], "hundred"]
        n %= 100
    if n >= 20:
        out.append(_TENS[n // 10])
        if n % 10:
            out.append(_ONES[n % 10])
    elif n > 0:
        out.append(_ONES[n])
    return out


def english_int(n):
    if n == 0:
        return ["zero"]
    parts, i = [], 0
    while n > 0 and i < len(_SCALE):
        chunk = n % 1000
        if chunk:
            w = _below1000(chunk)
            if _SCALE[i]:
                w.append(_SCALE[i])
            parts = w + parts
        n //= 1000
        i += 1
    return parts


_HI = 'शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे'.split()


def hindi_int(n):
    if n < 100:
        return [_HI[n]]
    out = []
    for size, name in ((10 ** 7, "करोड़"), (10 ** 5, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        if n >= size:
            q, n = divmod(n, size)
            out += hindi_int(q) + [name]
    if n:
        out += [_HI[n]] if n < 100 else hindi_int(n)
    return out


def number_words(s, lang):
    s = s.replace(",", "")
    if lang == "eng":
        if "." in s:
            ip, _, fp = s.partition(".")
            words = english_int(int(ip)) if ip.isdigit() else ["zero"]
            return words + ["point"] + [_ONES[int(c)] for c in fp if c.isdigit()]
        if s.isdigit() and len(s) <= 15:
            n = int(s)
            if len(s) == 4 and 1100 <= n <= 2099 and not (2000 <= n <= 2009) and n % 100:
                return english_int(n // 100) + (english_int(n % 100) if n % 100 >= 10
                                                 else ["oh", _ONES[n % 100]])
            return english_int(n)
    if lang == "hin" and s.isdigit() and len(s) <= 9:
        return hindi_int(int(s))
    if lang not in DIGITS:
        return []                                  # a language without number rules: digits are skipped
    d = DIGITS[lang]
    return [d[int(c)] for c in s if c.isdigit()]


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")

_LETTER_NAMES = {
    "a": "ay", "b": "bee", "c": "see", "d": "dee", "e": "ee", "f": "eff", "g": "jee", "h": "aitch",
    "i": "eye", "j": "jay", "k": "kay", "l": "el", "m": "em", "n": "en", "o": "oh", "p": "pee",
    "q": "cue", "r": "ar", "s": "ess", "t": "tee", "u": "you", "v": "vee", "w": "double you",
    "x": "ex", "y": "why", "z": "zee",
}
_ABBREV = (
    (r"\bMr\.", "mister"), (r"\bMrs\.", "missus"), (r"\bMs\.", "miss"), (r"\bDr\.", "doctor"),
    (r"\bProf\.", "professor"), (r"\bvs\.?(?=\s)", "versus"), (r"\betc\.", "et cetera"),
    (r"\be\.g\.", "for example"), (r"\bi\.e\.", "that is"), (r"\bNo\.(?=\s*\d)", "number"),
)
_SYMBOLS = (("&", " and "), ("%", " percent"), ("@", " at "), ("+", " plus "), ("=", " equals "),
            ("#", " number "), ("*", " star "), ("_", " underscore "), ("\\", " backslash "),
            ("/", " slash "), ("<", " less than "), (">", " greater than "))
_ACRONYM = re.compile(r"\b([A-Z]{2,6})(?=\b|'s\b|s\b)")
_ORD = re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.I)
_MONEY = re.compile(r"\$(\d[\d,]*(?:\.\d+)?)")
_ORDINAL_WORDS = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
                  "nine": "ninth", "twelve": "twelfth"}


def _spell(letters):
    return " ".join(_LETTER_NAMES[c] for c in letters.lower() if c in _LETTER_NAMES)


def _ordinal(n):
    words = english_int(int(n.replace(",", "")))
    last = words[-1]
    if last in _ORDINAL_WORDS:
        last = _ORDINAL_WORDS[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    elif last == "hundred" or last == "thousand" or last == "million":
        last += "th"
    else:
        last += "th"
    return " ".join(words[:-1] + [last])


def english_prepare(text):
    """Make English text easier for a character based voice: abbreviations, symbols, acronyms."""
    t = text.strip()
    if len(t) == 1 and t.lower() in _LETTER_NAMES:            # a single letter: say its name
        return _LETTER_NAMES[t.lower()]
    for pat, rep in _ABBREV:
        text = re.sub(pat, rep, text)
    text = _MONEY.sub(lambda m: m.group(1) + (" dollar" if m.group(1) == "1" else " dollars"), text)
    text = _ORD.sub(lambda m: _ordinal(m.group(1)), text)
    skip = {"OK": "okay", "A": "a", "I": "i"}
    text = _ACRONYM.sub(lambda m: skip.get(m.group(1)) or _spell(m.group(1)), text)
    for sym, word in _SYMBOLS:
        text = text.replace(sym, word)
    return text


# modern Malayalam chillu letters -> old style sequence (base + virama + ZWJ)
_CHILLU = {"\u0d7a": "\u0d23\u0d4d\u200d", "\u0d7b": "\u0d28\u0d4d\u200d",
           "\u0d7c": "\u0d30\u0d4d\u200d", "\u0d7d": "\u0d32\u0d4d\u200d",
           "\u0d7e": "\u0d33\u0d4d\u200d", "\u0d7f": "\u0d15\u0d4d\u200d"}
_LATIN_CYR = [("shch", "щ"), ("sch", "щ"), ("zh", "ж"), ("kh", "х"), ("ch", "ч"), ("sh", "ш"), ("ts", "ц"),
              ("yo", "ё"), ("yu", "ю"), ("ya", "я"), ("ye", "е"), ("ph", "ф"), ("th", "т"), ("ee", "и"),
              ("oo", "у"), ("ck", "к"), ("qu", "кв"), ("x", "кс"), ("a", "а"), ("b", "б"), ("c", "к"),
              ("d", "д"), ("e", "е"), ("f", "ф"), ("g", "г"), ("h", "х"), ("i", "и"), ("j", "дж"),
              ("k", "к"), ("l", "л"), ("m", "м"), ("n", "н"), ("o", "о"), ("p", "п"), ("q", "к"),
              ("r", "р"), ("s", "с"), ("t", "т"), ("u", "у"), ("v", "в"), ("w", "в"), ("y", "и"),
              ("z", "з")]


def latin_to_cyrillic(text):
    """Latin letters are read with Russian sounds (the Russian and Ukrainian voices know no Latin)."""
    out, i, t = [], 0, text.lower()
    while i < len(t):
        for lat, cyr in _LATIN_CYR:
            if t.startswith(lat, i):
                out.append(cyr)
                i += len(lat)
                break
        else:
            out.append(t[i])
            i += 1
    return "".join(out)


_LATIN_DEV = [("kh", "ख"), ("gh", "घ"), ("ch", "च"), ("chh", "छ"), ("jh", "झ"), ("th", "थ"), ("dh", "ध"), ("ph", "फ"),
              ("bh", "भ"), ("sh", "श"), ("aa", "आ"), ("ee", "ई"), ("oo", "ऊ"), ("ai", "ऐ"), ("au", "औ"),
              ("a", "अ"), ("b", "ब"), ("c", "क"), ("d", "द"), ("e", "ए"), ("f", "फ"), ("g", "ग"), ("h", "ह"),
              ("i", "इ"), ("j", "ज"), ("k", "क"), ("l", "ल"), ("m", "म"), ("n", "न"), ("o", "ओ"), ("p", "प"),
              ("q", "क"), ("r", "र"), ("s", "स"), ("t", "त"), ("u", "उ"), ("v", "व"), ("w", "व"), ("x", "क्स"),
              ("y", "य"), ("z", "ज़")]


def latin_to_devanagari(text):
    """Latin letters are read with Hindi sounds (the Hindi voice knows no Latin letters)."""
    out, i, t = [], 0, text.lower()
    pairs = sorted(_LATIN_DEV, key=lambda p: -len(p[0]))
    while i < len(t):
        for lat, dev in pairs:
            if t.startswith(lat, i):
                out.append(dev)
                i += len(lat)
                break
        else:
            out.append(t[i])
            i += 1
    return "".join(out)


_ARABIC_ALT = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ؤ": "و", "ئ": "ي", "ة": "ه", "ء": "",
               "ک": "ك", "ی": "ي", "ك": "ک", "ي": "ی", "ۀ": "ه", "ہ": "ه", "ە": "ه"}
_ARABIC_MARKS = set(chr(c) for c in list(range(0x064B, 0x0653)) + [0x0670, 0x0640, 0x0654, 0x0655, 0x0656])
_SPACES = " \t\u00a0\u2009\u200a\u2002\u2003"


class Frontend(object):
    def __init__(self, lang, vocab_lines):
        self.lang = lang
        self.symbols = vocab_lines
        self.sym = {c: i for i, c in enumerate(vocab_lines)}
        self.dropped = {}

    def normalise(self, text):
        text = unicodedata.normalize("NFC", text)
        if self.lang == "eng":
            text = english_prepare(text)
        text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
        if self.lang in ("mal", "hin", "rus", "ukr"):
            try:
                from .phonetics import convert_latin_words
                converted = convert_latin_words(text, self.lang)
                if converted is not None:
                    text = converted
            except Exception:
                pass
        text = _NUM.sub(lambda m: " " + " ".join(number_words(m.group(0), self.lang)) + " ", text)
        text = text.lower()
        if self.lang in ("rus", "ukr"):
            text = latin_to_cyrillic(text)
        elif self.lang == "hin":
            text = latin_to_devanagari(text)
        return text

    def _map_char(self, c):
        """Return a list of ids for one character, trying fallbacks; [] if unknown."""
        sym = self.sym
        i = sym.get(c)
        if i is not None:
            return [i]
        if c in _SPACES or c in "\n\r":
            sp = sym.get(" ")
            return [sp] if sp is not None else []
        if c in _ARABIC_MARKS:                  # vowel marks the voice does not know are skipped silently
            return []
        if c in _ARABIC_ALT:
            alt = _ARABIC_ALT[c]
            if all(x in sym for x in alt):
                return [sym[x] for x in alt]
        alt = _CHILLU.get(c)
        if alt and all(x in sym for x in alt):
            return [sym[x] for x in alt]
        for form in ("NFD", "NFKD"):
            d = unicodedata.normalize(form, c)
            if d != c and all(x in sym for x in d):
                return [sym[x] for x in d]
        # drop ZWJ/ZWNJ silently, strip combining marks as a last resort
        if c in "\u200c\u200d":
            return []
        base = "".join(x for x in unicodedata.normalize("NFD", c) if not unicodedata.combining(x))
        if base and base != c and all(x in sym for x in base):
            return [sym[x] for x in base]
        return None

    def ids(self, text):
        """Return the id sequence (with the blank token 0 interspersed) for one chunk."""
        text = self.normalise(text)
        toks = []
        for c in text:
            m = self._map_char(c)
            if m is None:
                if not unicodedata.category(c).startswith(("P", "S", "C", "Z")):   # report letters only
                    self.dropped[c] = self.dropped.get(c, 0) + 1
            else:
                toks.extend(m)
        sp = self.sym.get(" ")
        out, prev = [], None
        for t in toks:
            if t == sp and (prev == sp or prev is None):
                continue
            out.append(t)
            prev = t
        while out and out[-1] == sp:
            out.pop()
        if not out:
            return []
        seq = [0]
        for t in out:
            seq += [t, 0]
        return seq


_SPLIT = re.compile(r"([^.!?;:\n\u0964\u06d4\u061f\u061b]+[.!?;:\n\u0964\u06d4\u061f\u061b]*)")


def _cut_point(s, limit, minimum):
    """Where to cut s (at most `limit` characters): after a comma, else at a space, else at the limit."""
    best = max(s.rfind(",", 0, limit), s.rfind("\u060c", 0, limit))
    if best >= minimum:
        return best + 1
    sp = s.rfind(" ", 0, limit)
    return sp if sp >= minimum else limit


def chunks(text, limit=100, first=36):
    """Split text into (piece, pause_ms) pairs.

    Like the Google TTS add-on does: the very first piece is short, so that sound starts early; the
    later pieces are longer, so that there are few boundaries (waits) in a long text."""
    out = []
    pieces = []
    for m in _SPLIT.finditer(text):
        s = m.group(1)
        if not s.strip():
            continue
        end = s.rstrip()[-1:]
        pause = 350 if end in ".!?\u0964\u06d4\u061f" else (220 if end in ";:\n\u061b" else 120)
        pieces.append((s.strip(), pause))
    for s, pause in pieces:
        while len(s) > limit:
            cut = _cut_point(s, limit, 24)
            out.append((s[:cut].strip(), 60))
            s = s[cut:].strip()
        if s:
            out.append((s, pause))
    # a short first piece: cut the first long piece after a comma or a space
    if out and len(out[0][0]) > first + 14:
        s, pause = out[0]
        cut = _cut_point(s, first + 8, 14)
        if 0 < cut < len(s) - 6:
            out[0:1] = [(s[:cut].strip(), 40), (s[cut:].strip(), pause)]
    return out


def take_piece(text, max_chars):
    """Cut the next piece (at most max_chars long, at a sentence end, a comma or a space) off the text.
    Returns (piece, pause in ms, the rest)."""
    text = text.strip()
    if len(text) <= max_chars:
        cut = len(text)
    else:
        window = text[:max_chars + 1]
        cut = -1
        for pos in range(len(window) - 1, 17, -1):
            if window[pos - 1] in ".!?\u0964\u06d4\u061f;:\n\u061b":
                cut = pos
                break
        if cut < 0:
            for pos in range(len(window) - 1, 17, -1):
                if window[pos - 1] in ",\u060c":
                    cut = pos
                    break
        if cut < 0:
            sp = window.rfind(" ", 18)
            cut = sp if sp > 0 else max_chars
    piece = text[:cut].strip()
    end = piece[-1:] if piece else ""
    pause = 350 if end in ".!?\u0964\u06d4\u061f" else (220 if end in ";:\n\u061b" else (120 if end in ",\u060c" else 40))
    return piece, pause, text[cut:].strip()
