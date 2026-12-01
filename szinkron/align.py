"""Időzítés – saját fejlesztés, nincs benne AI.

Feladat: a magyar mondatok férjenek bele az eredeti beszéd időablakába.
- merge_short: a túl rövid, egymáshoz tapadó Whisper-szegmenseket összevonja
- add_slots: kiszámolja, mennyi idő áll rendelkezésre egy mondatra
  (a következő mondat kezdetéig, kis szünettel)
- plan_speed: eldönti, mennyire kell gyorsítani/lassítani a generált hangot
"""
from __future__ import annotations


# A Whisper sokszor nagyon rövid darabokra vág; ezeket összevonjuk, hogy legyen
# értelmes mondat a fordításhoz: max. 0,3 mp szünet, 1,5 mp alatti darab, max. 12 mp összesen.
def merge_short(segments: list[dict], max_gap: float = 0.3, short: float = 1.5,
                max_len: float = 12.0) -> list[dict]:
    out: list[dict] = []
    for s in segments:
        s = dict(s)
        # Ha van előző szegmens, megnézzük, összevonható-e vele.
        if out:
            prev = out[-1]
            # gap: szünet a két szegmens között; p_dur, s_dur: a két szegmens hossza.
            gap = s["start"] - prev["end"]
            p_dur = prev["end"] - prev["start"]
            s_dur = s["end"] - s["start"]
            # Összevonás, ha szinte összeérnek, valamelyik nagyon rövid, és együtt sem hosszabbak 12 mp-nél.
            if gap <= max_gap and (p_dur < short or s_dur < short) and s["end"] - prev["start"] <= max_len:
                prev["end"] = s["end"]
                prev["text"] = f"{prev['text']} {s['text']}".strip()
                continue
        out.append(s)
    return out


# Időablak (slot) minden mondatra: legalább az eredeti hossza, legfeljebb +1,5 mp,
# és a következő mondat előtt margin-nal (0,08 mp) véget kell érnie.
def add_slots(segments: list[dict], total_duration: float, margin: float = 0.08,
              max_extra: float = 1.5) -> list[dict]:
    """slot = rendelkezésre álló idő (s). Legalább az eredeti hossz, legfeljebb
    max_extra-val több, és nem lóghat bele a következő mondatba."""
    out = []
    for i, s in enumerate(segments):
        s = dict(s)
        # A következő mondat kezdete (az utolsónál a videó vége) – eddig tarthat ez a mondat.
        nxt = segments[i + 1]["start"] if i + 1 < len(segments) else total_duration
        # Felső határ: a következő mondat előtt margin-nal, de legfeljebb max_extra-val az eredeti vége után.
        limit = min(nxt - margin, s["end"] + max_extra)
        # A slot legalább az eredeti hossz (ha a következő mondat túl korán jön, akkor is).
        s["slot"] = round(max(s["end"] - s["start"], limit - s["start"]), 3)
        out.append(s)
    return out


# Eldönti az utólagos tempót: rövidebb hangnál enyhe lassítás (min. 0,92×),
# hosszabbnál gyorsítás legfeljebb max_speedup-ig; visszaadja azt is, belefér-e.
def plan_speed(tts_dur: float, orig_dur: float, slot: float,
               max_speedup: float = 1.30, min_speed: float = 0.92) -> tuple[float, bool]:
    """Visszatérés: (sebességszorzó, belefér-e).
    speed > 1 gyorsítás, speed < 1 lassítás."""
    # Hibás bemenetnél nem változtatunk a tempón.
    if tts_dur <= 0 or slot <= 0:
        return 1.0, True
    # Belefér: ha rövidebb lett az eredetinél, kicsit lassítunk (de legfeljebb 0,92×-re).
    if tts_dur <= slot:
        if tts_dur < orig_dur:  # rövidebb lett: kicsit lassíthatunk, hogy természetesebb legyen
            return round(max(min_speed, tts_dur / orig_dur), 4), True
        return 1.0, True
    # Nem fér bele: ennyiszer kellene gyorsítani; legfeljebb max_speedup-ot engedünk, és jelezzük, ha ez nem elég.
    need = tts_dur / slot
    return round(min(need, max_speedup), 4), need <= max_speedup


# Másodperc → SRT-időbélyeg (óó:pp:mm,ezr).
def fmt_ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# SRT-felirat a szegmensekből (a magyar szöveggel).
def to_srt(segments: list[dict], key: str = "hu") -> str:
    lines = []
    for i, s in enumerate(segments, 1):
        lines += [str(i), f"{fmt_ts(s['start'])} --> {fmt_ts(s['end'])}", s[key], ""]
    return "\n".join(lines)
