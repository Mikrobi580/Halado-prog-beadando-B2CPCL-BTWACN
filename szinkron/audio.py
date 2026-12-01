"""Hangkezelés ffmpeg-gel és numpy-val (nem AI lépések)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


# Külső parancs (ffmpeg) futtatása; hiba esetén az ffmpeg üzenetével együtt kivételt dob.
def run(cmd: list[str], cwd: Path | None = None) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=cwd)
    if res.returncode != 0:
        raise RuntimeError(f"Hiba a parancsban: {' '.join(cmd)}\n{res.stderr[-2000:]}")


# Hangsáv kinyerése a videóból sztereó WAV-ba.
def extract_audio(video: Path, out_wav: Path, sr: int = 44100) -> Path:
    """Hangsáv kinyerése a videóból (sztereó WAV)."""
    run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "2", "-ar", str(sr), str(out_wav)])
    return out_wav


# Hangfájl hossza másodpercben.
def duration(path: Path) -> float:
    info = sf.info(str(path))
    return info.frames / info.samplerate


# Az ffmpeg atempo szűrője csak 0,5–2,0× között működik, ezen kívül láncolni kell.
def atempo_chain(speed: float) -> str:
    """Az ffmpeg atempo szűrője 0.5–2.0 között működik, ezen kívül láncolni kell."""
    parts = []
    while speed > 2.0:
        parts.append("atempo=2.0")
        speed /= 2.0
    while speed < 0.5:
        parts.append("atempo=0.5")
        speed /= 0.5
    parts.append(f"atempo={speed:.4f}")
    return ",".join(parts)


# Tempóváltás hangmagasság-tartással, monó, adott mintavételezéssel.
def change_speed(in_wav: Path, out_wav: Path, speed: float, sr: int) -> Path:
    """Tempó változtatása hangmagasság-tartással + átmintavételezés monóra."""
    filt = atempo_chain(speed) if abs(speed - 1.0) > 1e-3 else "anull"
    run(["ffmpeg", "-y", "-i", str(in_wav), "-filter:a", filt, "-ac", "1", "-ar", str(sr), str(out_wav)])
    return out_wav


def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20))


# Keverés: a magyar klipeket az eredeti időpontjukra tesszük egy üres sávra,
# ami túllóg az időablakon, lecsengetéssel levágjuk, majd rákeverjük a halkított háttérre.
def mix_timeline(clips: list[tuple[float, Path, float]], background: Path | None, total_sec: float,
                 sr: int, voice_db: float = 0.0, bg_db: float = -3.0,
                 duck_db: float = -7.0) -> np.ndarray:
    """A beszédklipeket a kezdőidejükre helyezi, és rákeveri a háttérre.

    clips: (kezdőidő s, mono wav útvonal, max. hossz s) hármasok –
           ami a max. hosszon túllóg, rövid lecsengetéssel levágjuk
    Visszatérés: (minták, 2) alakú float32 tömb.
    """
    # Üres hangsáv a videó teljes hosszára (mintaszámban).
    n = int(total_sec * sr) + 1
    voice = np.zeros(n, dtype=np.float32)
    for start, path, max_len in clips:
        data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        assert file_sr == sr, f"{path} mintavétele {file_sr}, várt {sr}"
        mono = data.mean(axis=1)
        # Ha egy klip hosszabb az időablakánál, levágjuk, és a végét 50 ms alatt lehalkítjuk.
        limit = int(max_len * sr)
        if len(mono) > limit > 0:
            mono = mono[:limit].copy()
            fade = min(len(mono), int(0.05 * sr))
            mono[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        # A klip az eredeti mondat kezdőidejére kerül.
        i = int(round(start * sr))
        if i >= n:
            continue
        end = min(n, i + len(mono))
        voice[i:end] += mono[: end - i]
    voice *= db_to_gain(voice_db)

    out = np.stack([voice, voice], axis=1)
    if background is not None:
        bg, bg_sr = sf.read(str(background), dtype="float32", always_2d=True)
        assert bg_sr == sr
        if bg.shape[1] == 1:
            bg = np.repeat(bg, 2, axis=1)
        m = min(n, len(bg))
        # A háttér hangereje: alapból -3 dB, és ahol beszéd van, még -7 dB (ducking).
        gain = db_to_gain(bg_db) * duck_envelope(voice[:m], sr, duck_db)
        out[:m] += bg[:m, :2] * gain[:, None]

    peak = float(np.abs(out).max()) if out.size else 0.0
    # Ha a keverés túlvezérelne, az egészet arányosan lehalkítjuk (nincs recsegés).
    if peak > 0.99:  # klippelés elleni normalizálás
        out *= 0.99 / peak
    return out


# Ducking: ahol a szinkronhang szól, a háttér duck_db-vel (-7 dB) halkabb;
# gyors lehalkítás (0,08 mp), lassú visszaúszás (0,35 mp), hogy ne pumpáljon.
def duck_envelope(voice: np.ndarray, sr: int, duck_db: float, hop_s: float = 0.02,
                  attack_s: float = 0.08, release_s: float = 0.35) -> np.ndarray:
    """Háttér-halkítás (ducking): ahol szól a szinkronhang, a háttér duck_db-vel halkabb.
    Gyors lehalkítás, lassabb visszaúszás, hogy ne „pumpáljon”."""
    n = len(voice)
    hop = max(1, int(hop_s * sr))
    frames = max(1, int(np.ceil(n / hop)))
    padded = np.zeros(frames * hop, dtype=np.float32)
    padded[:n] = voice
    # 20 ms-os ablakokban megmérjük a szinkronhang erejét (RMS).
    rms = np.sqrt(np.mean(padded.reshape(frames, hop) ** 2, axis=1))
    # Ahol a hang erősebb egy küszöbnél, ott beszéd van.
    active = rms > 0.005
    target = np.where(active, db_to_gain(duck_db), 1.0)
    env = np.empty(frames, dtype=np.float32)
    g = 1.0
    a_coef = np.exp(-hop_s / attack_s)
    r_coef = np.exp(-hop_s / release_s)
    # Simítás: lehalkításnál gyors (attack), visszahangosításnál lassú (release) átmenet.
    for i, t in enumerate(target):
        c = a_coef if t < g else r_coef
        g = t + (g - t) * c
        env[i] = g
    return np.interp(np.arange(n), np.arange(frames) * hop + hop / 2, env).astype(np.float32)


# A videó felbontása (a felirat méretezéséhez).
def video_size(path: Path) -> tuple[int, int]:
    res = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    w, h = res.stdout.strip().split("x")[:2]
    return int(w), int(h)


# A videó kodekje: ha H.264, felirat nélkül újrakódolás nélkül másolható.
def video_codec(path: Path) -> str:
    res = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=codec_name", "-of", "default=nw=1:nk=1", str(path)],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    return res.stdout.strip()


# Kész videó összeállítása: eredeti kép + magyar hang (+ eredeti hang 2. sávként) + felirat.
def mux(video: Path, audio_wav: Path, out_mp4: Path, keep_original: bool = True,
        subtitles: Path | None = None) -> Path:
    """Új hangsáv a videóra. keep_original esetén az eredeti hang 2. sávként megmarad.
    subtitles: .ass fájl, amit a képre égetünk (ilyenkor újrakódolás kell)."""
    video, audio_wav, out_mp4 = Path(video).resolve(), Path(audio_wav).resolve(), Path(out_mp4).resolve()
    cmd = ["ffmpeg", "-y", "-i", str(video), "-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0"]
    # Az eredeti hangsáv 2. sávként megmarad a videóban (lejátszóban átváltható).
    if keep_original:
        cmd += ["-map", "0:a:0?"]
    # Felirat ráégetése az ffmpeg ass szűrőjével (ehhez kell a libass).
    if subtitles is not None:
        # a szűrőben az útvonal escape-elése macerás, ezért a felirat mappájából futtatjuk
        cmd += ["-vf", f"ass={Path(subtitles).name}"]
    # H.264 videónál felirat nélkül a képet újrakódolás nélkül átmásoljuk (gyors).
    if subtitles is None and video_codec(video) == "h264":
        cmd += ["-c:v", "copy"]
    else:  # bármilyen más formátumot H.264-re kódolunk, hogy minden lejátszó vigye
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"]
    cmd += ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            "-metadata:s:a:0", "language=hun"]
    if keep_original:
        cmd += ["-metadata:s:a:1", "title=Eredeti"]
        # A magyar sáv legyen az alapértelmezett: az eredeti sáv különben a forrásvideóból
        # örökli a "default" jelölést, és a lejátszó az angol hangot játssza le.
        cmd += ["-disposition:a:0", "default", "-disposition:a:1", "0"]
    cmd += ["-shortest", str(out_mp4)]
    run(cmd, cwd=Path(subtitles).resolve().parent if subtitles is not None else None)
    return out_mp4


# Egy szakasz kivágása a hangból (a hangmintához).
def cut(in_wav: Path, out_wav: Path, start: float, end: float) -> Path:
    run(["ffmpeg", "-y", "-i", str(in_wav), "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
         "-ac", "1", "-ar", "22050", str(out_wav)])
    return out_wav
