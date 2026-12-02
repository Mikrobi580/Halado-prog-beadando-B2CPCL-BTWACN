"""Égetett felirat: a magyar szavak sárgán jelennek meg, abban a pillanatban,
amikor a szinkronhang kimondja őket.

A szavak időzítése: a Whisper visszahallgatja a generált magyar klipet, és
szóidőbélyegeket ad. Mivel a felismert szavak nem mindig egyeznek betűre a mi
szövegünkkel, a szövegünk szavait karakterarány alapján képezzük rá a felismert
idővonalra (map_word_times). Ha a felismerés üres, egyenletesen osztjuk el.
"""
from __future__ import annotations

import numpy as np


# Szóhosszakból halmozott arányok 0 és 1 között (hol tart a szöveg karakterben).
def _cum_fracs(lengths: list[int]) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(lengths)]).astype(float)
    return c / c[-1] if c[-1] > 0 else c


# A saját szövegünk szavaihoz időt rendel: a Whisper által felismert szavak idővonalára
# karakterarány szerint interpolálunk, mert a felismert szavak nem mindig egyeznek betűre.
def map_word_times(text: str, asr_words: list[tuple[float, float, str]],
                   clip_dur: float) -> list[tuple[float, float, str]]:
    """A szöveg minden szavához (kezdet, vég) időt rendel a klipen belül."""
    # A saját szövegünk szavai és a szavak relatív helye karakterben (0..1).
    words = text.split()
    if not words:
        return []
    tf = _cum_fracs([len(w) for w in words])
    # A Whisper által felismert szavak (üreseket és hibás időket kiszűrve).
    asr = [(s, e, w) for s, e, w in asr_words if w and e >= s]
    if asr:
        # A felismert szavak relatív helye karakterben, és hozzá a valós időpontok.
        af = _cum_fracs([max(1, len(w)) for _, _, w in asr])
        xs, ts = [], []
        for i, (s, e, _) in enumerate(asr):
            xs += [af[i], af[i + 1]]
            ts += [s, e]
        xs, ts = np.array(xs), np.maximum.accumulate(np.array(ts))
    else:
        # Ha a Whisper semmit nem hallott: a szavakat egyenletesen osztjuk el a klip hosszán.
        xs, ts = np.array([0.0, 1.0]), np.array([0.0, clip_dur])
    out = []
    for i, w in enumerate(words):
        # Lineáris interpoláció: a szó relatív helyéből megkapjuk az időpontját.
        a = float(np.interp(tf[i], xs, ts))
        b = float(np.interp(tf[i + 1], xs, ts))
        out.append((round(a, 3), round(max(b, a + 0.05), 3), w))
    return out


# Feliratsorokra bontás: max. karakterszám, hosszabb szünetnél vagy mondatvégnél új sor.
def chunk_words(words: list[tuple[float, float, str]], max_chars: int,
                max_pause: float = 0.6) -> list[list[tuple[float, float, str]]]:
    """Sorokra bontás: egy sor legfeljebb max_chars karakter, és hosszabb szünetnél
    vagy mondatvégnél új sor kezdődik."""
    lines, cur, n = [], [], 0
    for w in words:
        need = len(w[2]) + (1 if cur else 0)
        new_line = cur and (n + need > max_chars or w[0] - cur[-1][1] > max_pause
                            or cur[-1][2][-1:] in ".!?")
        if new_line:
            lines.append(cur)
            cur, n = [], 0
            need = len(w[2])
        cur.append(w)
        n += need
    if cur:
        lines.append(cur)
    return lines


# Másodperc → ASS-időformátum (ó:pp:mm.cc).
def ass_time(t: float) -> str:
    cs = int(round(max(0.0, t) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


# Az ASS-ben különleges karakterek ({ } \) kiszűrése.
def _esc(w: str) -> str:
    return w.replace("\\", "").replace("{", "(").replace("}", ")")


# Betűméret, körvonal, margó és sorhossz a videó méretéből (álló videónál feljebb kerül).
def layout(width: int, height: int) -> dict:
    # Álló videó (pl. TikTok/Shorts): a felirat feljebb kerül, hogy ne takarja a lejátszó gombjait.
    vertical = height > width
    fs = int(round(min(height * 0.058, width * 0.085)))
    return {
        "fontsize": fs,
        "outline": max(2, round(fs * 0.09)),
        "margin_v": int(height * (0.20 if vertical else 0.07)),
        "max_chars": max(12, min(42, int(width * 0.9 / (fs * 0.56)))),
    }


# Az ASS-felirat összeállítása: sárga stílus, és minden szó a kimondása pillanatában jelenik meg.
def build_ass(all_words: list[tuple[float, float, str]], width: int, height: int,
              hold: float = 0.35) -> str:
    """all_words: (globális kezdet, vég, szó). Minden sor addig látszik, amíg a
    következő el nem kezdődik (legfeljebb hold mp-cel az utolsó szó után)."""
    L = layout(width, height)
    head = (
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 2\nScaledBorderAndShadow: yes\n"
        f"PlayResX: {width}\nPlayResY: {height}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        # sárga betű (&H00 00FF FF = BGR), fekete körvonal és árnyék
        f"Style: Sarga,Arial,{L['fontsize']},&H0000FFFF,&H0000FFFF,&H00000000,&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,{L['outline']},1,2,20,20,{L['margin_v']},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    # Szavak sorokra bontása, majd soronként egy Dialogue esemény az ASS-ben.
    lines = chunk_words(sorted(all_words), L["max_chars"])
    events = []
    for i, line in enumerate(lines):
        start = line[0][0]
        end = line[-1][1] + hold
        if i + 1 < len(lines):
            end = min(end, lines[i + 1][0][0])
        end = max(end, line[-1][1])
        parts = []
        for s, _, w in line:
            ms = int(round((s - start) * 1000))
            # a szó láthatatlan (alpha FF), majd a kimondás pillanatában megjelenik
            parts.append(f"{{\\alpha&HFF&\\t({ms},{ms + 1},\\alpha&H00&)}}{_esc(w)}")
        events.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Sarga,,0,0,0,,{' '.join(parts)}")
    return head + "\n".join(events) + "\n"
