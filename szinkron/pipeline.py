"""A teljes feldolgozási lánc.

videó ──ffmpeg──► hang ──Demucs──► beszéd + háttér
beszéd ──Whisper──► szöveg + időbélyegek ──időzítés-előkészítés──►
──LLM/NLLB──► magyar szöveg (karakterkerettel) ──XTTS-v2──► magyar hang
──időzítés-illesztés (XTTS-tempó, ffmpeg-tempó, rövidíttetés)──►
──Whisper (visszahallgatás)──► szóidőzítés + érthetőség ──► sárga felirat
──keverés a halkított háttérrel──ffmpeg──► kész videó égetett felirattal

Minden köztes eredmény a munkamappába kerül (JSON + WAV), így a lépések
külön is vizsgálhatók, ismételt futtatáskor pedig újrahasznosulnak.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable

import soundfile as sf

from . import align, audio, subtitles
from .config import Config
from .download import fetch


def _jsonable(o):
    """numpy-típusok (bool_, float32, int64, ndarray) → sima Python-értékek a JSON-hoz."""
    if hasattr(o, "tolist"):  # numpy skalár és tömb
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


# Köztes eredmény mentése JSON-ba (átirat, fordítás, szegmensek, riport).
def _save(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_jsonable), encoding="utf-8")


# Korábban mentett köztes eredmény betöltése, ha létezik – így újrafuttatáskor nem kell mindent elölről.
def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# Szöveg normalizálása a WER-hez: kisbetű, írásjelek és fölös szóközök nélkül.
def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t.lower())).strip()


# Word Error Rate: mennyire tér el a visszahallott szöveg attól, amit az XTTS-nek adtunk.
def _wer(ref: str, hyp: str) -> float | None:
    try:
        import jiwer
        r, h = _norm(ref), _norm(hyp)
        return round(jiwer.wer(r, h), 3) if r else None
    except Exception:
        return None


# === A TELJES FELDOLGOZÁSI LÁNC ===
# Ezt hívja a webes felület (app.py) és a parancssor (__main__.py) is.
# progress: üzenetküldő függvény, ezzel jelzi a felületnek, melyik lépésnél tart.
def run(source: str, out_root: Path, cfg: Config | None = None, separate: bool = True,
        keep_original: bool = True, progress: Callable[[str], None] = print) -> dict:
    # Ha nem kaptunk beállításokat, az alapértelmezett Config (config.py + .env) kell.
    cfg = cfg or Config()
    # t0: a futás kezdete; timings: lépésnév → másodperc, a riportba kerül.
    t0 = time.time()
    timings: dict[str, float] = {}

    # Lépésenkénti futási idő mérése a riporthoz.
    def step(name: str):
        timings[name] = round(time.time() - t0 - sum(timings.values()), 1)

    out_root = Path(out_root)
    progress("0/8 Bemenet beszerzése…")
    # 0. lépés: helyi fájl, vagy YouTube-link esetén letöltés (download.py).
    video = fetch(source, out_root / "_letoltes")
    # Munkamappa a videó nevével (pl. outputs/1mTBPIQNdG4/): ide kerül minden köztes fájl.
    work = out_root / video.stem
    work.mkdir(parents=True, exist_ok=True)
    step("bemenet")

    # 1. hang kinyerése
    progress("1/8 Hang kinyerése (ffmpeg)…")
    # Az eredeti hangsáv WAV-ba mentése ffmpeg-gel; ha már megvan, újrahasznosítjuk.
    full = work / "eredeti.wav"
    if not full.exists():
        audio.extract_audio(video, full, cfg.sample_rate)
    # A videó teljes hossza mp-ben: kell az utolsó mondat időablakához és a keveréshez.
    total = audio.duration(full)
    step("hang_kinyerese")

    # 2. Demucs
    # 1. AI-modell: Demucs – beszéd (vocals) és háttér (no_vocals) szétválasztása.
    # Ha ki van kapcsolva, a teljes hang megy tovább, és nincs külön háttérsáv.
    if separate:
        progress("2/8 Beszéd és háttér szétválasztása (Demucs)…")
        from .separate import separate as demucs
        # A Demucs ide írja a kimenetet: <munkamappa>/htdemucs/eredeti/vocals.wav és no_vocals.wav.
        vocals = work / cfg.demucs_model / full.stem / "vocals.wav"
        background = vocals.with_name("no_vocals.wav")
        # Ha egy korábbi futásból már megvan, nem futtatjuk újra (a Demucs lassú).
        if not vocals.exists():
            vocals, background = demucs(full, work, cfg.demucs_model, cfg.device)
    else:
        # Demucs nélkül: a Whisper az eredeti hangot kapja, háttér nincs (nem keverünk vissza semmit).
        vocals, background = full, None
    step("demucs")

    # 3. Whisper
    progress(f"3/8 Beszédfelismerés (Whisper {cfg.whisper_model})…")
    from . import transcribe as asr
    # 2. AI-modell: Whisper – a tiszta beszédsávból szöveg + időbélyegek.
    # Csak akkor fut újra, ha nincs mentett átirat, vagy más Whisper-modellel készült.
    tr_path = work / "1_atirat.json"
    tr = _load(tr_path)
    if tr is None or tr.get("model") != cfg.whisper_model:
        # segs: [{start, end, text}, ...]; lang: a felismert nyelv kódja (pl. 'en').
        segs, lang = asr.transcribe(vocals, cfg.whisper_model, cfg.device, cfg.source_lang)
        # A modell nevét is elmentjük, hogy tudjuk, melyik Whisperrel készült az átirat.
        tr = {"model": cfg.whisper_model, "language": lang, "segments": segs}
        _save(tr_path, tr)
    # Ha a Whisper semmit nem hallott (pl. csak zene van), itt leállunk.
    if not tr["segments"]:
        raise RuntimeError("Nem találtam beszédet a videóban.")
    # Saját időzítés: rövid szegmensek összevonása, majd minden mondat időablaka (slot).
    segments = align.add_slots(align.merge_short(tr["segments"]), total, cfg.gap_margin)
    step("whisper")

    # 4. Fordítás
    progress("4/8 Fordítás magyarra…")
    from . import translate as tl
    # 3. AI-modell: fordítás magyarra (LLM karakterkerettel, vagy NLLB tartalék).
    # Újrafordít, ha nincs mentett fordítás, megváltozott a szöveg vagy a fordítómotor.
    fo_path = work / "2_forditas.json"
    fo = _load(fo_path)
    # A mostani mondatok szövege: ha eltér a mentett fordításétól, újra kell fordítani.
    texts_now = [s["text"] for s in segments]
    if fo is None or [s["text"] for s in fo["segments"]] != texts_now \
            or fo.get("engine") != tl.engine_name(cfg):
        # texts: magyar mondatok ugyanabban a sorrendben; engine: 'llm:anthropic', 'llm:openai' vagy 'nllb'.
        texts, engine = tl.translate(segments, tr["language"], cfg)
        for s, t in zip(segments, texts):
            # Minden szegmens kap egy 'hu' mezőt a magyar fordítással.
            s["hu"] = t
        fo = {"engine": engine, "segments": segments}
        _save(fo_path, fo)
    segments = [dict(s) for s in fo["segments"]]
    step("forditas")

    # 5. TTS + időzítés
    progress("5/8 Hangminta és magyar hang generálása (XTTS-v2)…")
    from .tts import Speaker, build_reference, clean_text
    # 4. AI-modell: XTTS-v2 – hangminta a Demucs beszédsávjából, ebből klónozza a hangot.
    ref = build_reference(vocals, segments, work / "hangminta.wav", work / "ref")
    # A modell és a hanglenyomat egyszer töltődik be, utána minden mondatot ezzel mondatunk ki.
    speaker = Speaker(cfg.tts_model, ref, cfg.device, cfg.tts_temperature, cfg.tts_top_p,
                      cfg.tts_repetition_penalty, cfg.seed)
    clip_dir = work / "klipek"
    clip_dir.mkdir(exist_ok=True)
    # Mondatonként: magyar hang generálása + illesztés az időablakba.
    for i, s in enumerate(segments):
        progress(f"5/8 Magyar hang: {i + 1}/{len(segments)}")
        # orig: az eredeti mondat hossza mp-ben; s['slot']: a rendelkezésre álló időablak.
        orig = s["end"] - s["start"]
        # raw: az XTTS nyers kimenete (pl. klipek/0003_nyers.wav), még tempóváltás nélkül.
        raw = clip_dir / f"{i:04d}_nyers.wav"
        # Hányszor kellett rövidebb fordítást kérni ehhez a mondathoz (max. cfg.max_shorten_attempts = 2).
        s["shortened"] = 0
        # Háromszintű illesztés ciklusa:
        #  1) XTTS-tempó (a modell maga beszél gyorsabban), 2) ffmpeg-tempó,
        #  3) ha még mindig nem fér bele: rövidebb fordítás az LLM-től, és újra generálunk.
        while True:
            # Első próba normál tempóval.
            xspeed = 1.0
            speaker.say(s["hu"], raw, cfg.target_lang, xspeed)
            # Milyen hosszú lett a generált magyar hang.
            tts_dur = audio.duration(raw)
            # need > 1: hosszabb lett, mint az időablak.
            need = tts_dur / s["slot"]
            # Ha 5%-nál hosszabb, újragenerálunk az XTTS saját speed paraméterével (max. 1,25×).
            if need > 1.05:  # inkább a modell gyorsítson, az természetesebb
                xspeed = round(min(need, cfg.xtts_max_speed), 3)
                speaker.say(s["hu"], raw, cfg.target_lang, xspeed)
                tts_dur = audio.duration(raw)
            # Mennyit gyorsítson még az ffmpeg, és belefér-e így (align.py).
            speed, fits = align.plan_speed(tts_dur, orig, s["slot"], cfg.max_speedup, cfg.min_speed)
            # Kilépünk, ha belefért, ha elfogytak a rövidítési próbák, vagy ha nincs LLM (NLLB-vel nem tudunk rövidíteni).
            if fits or s["shortened"] >= cfg.max_shorten_attempts or not tl.can_shorten():
                break
            # Új karakterkeret: arányosan annyival rövidebb, amennyivel hosszabb lett a hang.
            budget = int(len(s["hu"]) * s["slot"] * cfg.max_speedup / tts_dur * 0.95)
            # Az LLM átfogalmazza rövidebbre, és a ciklus elölről generálja a hangot.
            s["hu"] = tl.shorten_llm(s["hu"], s["text"], max(8, budget), cfg.target_lang, cfg.llm_model)
            s["shortened"] += 1
        # final: a végleges klip (pl. klipek/0003.wav), ez kerül a keverésbe.
        final = clip_dir / f"{i:04d}.wav"
        # A végleges klip: tempóváltás hangmagasság-tartással (ffmpeg atempo).
        audio.change_speed(raw, final, speed, cfg.sample_rate)
        # Minden mért adatot elmentünk a szegmenshez: ebből lesz a 3_szegmensek.json és a riport.
        s.update(xtts_speed=xspeed, tts_dur=round(tts_dur, 3), speed=speed,
                 total_speed=round(xspeed * speed, 3), fits=fits,
                 final_dur=round(audio.duration(final), 3))
    step("tts_es_idozites")

    # 6. visszahallgatás: szóidőzítés a feliratnak + érthetőség
    progress(f"6/8 Magyar hang visszahallgatása (Whisper {cfg.align_whisper_model})…")
    # 5. AI-lépés: Whisper visszahallgatja a magyar klipeket –
    # ebből lesz a szavankénti felirat időzítése és az érthetőség (WER) mérése.
    all_words = []
    for i, s in enumerate(segments):
        clip = clip_dir / f"{i:04d}.wav"
        # ws: [(kezdet, vég, szó), ...] a klipen belül; heard: amit a Whisper kihallott.
        ws, heard = asr.words(clip, cfg.align_whisper_model, cfg.device, cfg.target_lang)
        s["visszahallott"] = heard
        spoken = clean_text(s["hu"])  # pontosan az a szöveg, amit az XTTS kimondott
        # Érthetőség: minél kisebb a WER, annál pontosabban hallja vissza a Whisper a magyar hangot.
        s["tts_wer"] = _wer(spoken, heard)
        # A felirat szavai csak az időablakon belül jelenhetnek meg.
        dur = min(s["final_dur"], s["slot"])
        for a, b, w in subtitles.map_word_times(spoken, ws, s["final_dur"]):
            if a < dur:
                # Globális időre váltunk: a mondat kezdete + a szó ideje a klipen belül.
                all_words.append((s["start"] + a, s["start"] + min(b, dur), w))
    # Felirat készítése a videó méretéhez igazítva (álló vagy fekvő), plusz SRT.
    width, height = audio.video_size(video)
    ass = work / "felirat.ass"
    ass.write_text(subtitles.build_ass(all_words, width, height), encoding="utf-8")
    (work / "magyar.srt").write_text(align.to_srt(segments, "hu"), encoding="utf-8")
    step("visszahallgatas_felirat")

    # 7–8. keverés, videó
    progress("7/8 Keverés a háttérrel…")
    # Keverés: minden klip az eredeti kezdőidejére kerül, a háttér beszéd alatt halkul.
    clips = [(s["start"], clip_dir / f"{i:04d}.wav", s["slot"]) for i, s in enumerate(segments)]
    # mixed: a kész szinkronhangsáv (magyar hang + halkított háttér), sztereó numpy tömb.
    mixed = audio.mix_timeline(clips, background, total, cfg.sample_rate,
                               cfg.voice_gain_db, cfg.background_gain_db, cfg.duck_db)
    dub_wav = work / "szinkron.wav"
    # Elmentjük szinkron.wav-ként, ezt teszi rá az ffmpeg a videóra.
    sf.write(str(dub_wav), mixed, cfg.sample_rate)
    progress("8/8 Videó összeállítása" + (" égetett felirattal" if cfg.burn_subtitles else "") + "…")
    # Kész videó: kép + magyar hangsáv (+ eredeti 2. sávként) + ráégetett felirat.
    out_mp4 = work / f"{video.stem}_magyar.mp4"
    # Ha a felirat ráégetése nem megy (pl. nincs libass az ffmpeg-ben), felirat nélkül készül el.
    try:
        audio.mux(video, dub_wav, out_mp4, keep_original, ass if cfg.burn_subtitles else None)
    except RuntimeError as e:
        if not cfg.burn_subtitles:
            raise
        # leggyakoribb ok: az ffmpeg libass nélkül van fordítva (nincs "ass" szűrő)
        print(e)
        progress("FIGYELEM: a felirat ráégetése nem sikerült (az ffmpeg-ben nincs libass?), "
                 "a videó felirat nélkül készül; a magyar.srt külön megvan.")
        audio.mux(video, dub_wav, out_mp4, keep_original, None)
    step("keveres_es_video")

    # Riport: statisztika a futásról (ezt mutatja a felület az összesítő kártyákon).
    wers = [s["tts_wer"] for s in segments if s.get("tts_wer") is not None]
    report = {
        "forras": source, "nyelv": tr["language"], "whisper": cfg.whisper_model,
        "fordito": fo["engine"], "hossz_s": round(total, 1), "szegmensek": len(segments),
        # Hány mondat nem fért bele gyorsítással és rövidítéssel sem.
        "nem_fert_bele": sum(1 for s in segments if not s["fits"]),
        "roviditve": sum(1 for s in segments if s["shortened"]),
        # Átlagos összes gyorsítás (XTTS-tempó × ffmpeg-tempó).
        "atlagos_tempo": round(sum(s["total_speed"] for s in segments) / len(segments), 3),
        "magyar_hang_ertheto_wer": round(sum(wers) / len(wers), 3) if wers else None,
        "futasi_ido_s": timings,
    }
    _save(work / "3_szegmensek.json", segments)
    _save(work / "riport.json", report)
    progress(f"Kész: {out_mp4}")
    return {"video": out_mp4, "srt": work / "magyar.srt", "report": report, "workdir": work}
