"""4. AI-modell: XTTS-v2 – magyar beszéd az eredeti beszélő klónozott hangján.

Hangminőségi javítások a sima tts_to_file híváshoz képest:
- a hangminta „lenyomatát” (conditioning latents) egyszer számoljuk ki, így minden
  mondat ugyanazon a hangon szól, és gyorsabb is
- alacsonyabb temperature / top_p: kevesebb hadarás, torzulás, „idegen” hang
- a modell saját speed paraméterével gyorsítunk (természetesebb, mint az utólagos)
- szövegtisztítás (gondolatjel, idézőjel, hiányzó mondatvégi írásjel → az XTTS
  ezekre hajlamos zajt, motyogást generálni)
- csend levágása a klip elejéről/végéről, hangerő-kiegyenlítés
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from . import audio

XTTS_SR = 24000


# Szövegtisztítás az XTTS előtt: gondolatjel, idézőjel, három pont és hiányzó mondatvég
# miatt az XTTS hajlamos motyogni vagy zajt generálni.
def clean_text(text: str) -> str:
    t = text.strip()
    t = re.sub(r'^[\s\-–—"„”“\'»«]+', "", t)            # nyitó gondolatjel, idézőjel
    t = re.sub(r'["„”“»«]', "", t)
    t = re.sub(r"\s*[–—-]\s+", ", ", t)                  # beszúrt gondolatjel → vessző
    t = re.sub(r"\.{2,}|…", ".", t)
    t = re.sub(r"\s+", " ", t).strip(" ,;:")
    if t and t[-1] not in ".!?":
        t += "."
    return t


# Csend levágása a klip elejéről és végéről (10 ms-os ablakok RMS-e alapján).
def trim_silence(wav: np.ndarray, sr: int, thresh_ratio: float = 0.04, pad: float = 0.04) -> np.ndarray:
    if wav.size == 0:
        return wav
    hop = int(0.01 * sr)
    frames = max(1, len(wav) // hop)
    rms = np.sqrt(np.mean(wav[: frames * hop].reshape(frames, hop) ** 2, axis=1) + 1e-12)
    active = np.where(rms > rms.max() * thresh_ratio)[0]
    if active.size == 0:
        return wav
    a = max(0, active[0] * hop - int(pad * sr))
    b = min(len(wav), (active[-1] + 1) * hop + int(pad * sr))
    return wav[a:b]


# Hangerő-kiegyenlítés célszintre (-18 dBFS), túlvezérlés ellen csúcskorláttal.
def normalize(wav: np.ndarray, target_dbfs: float = -18.0, peak: float = 0.95) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    out = wav * (10 ** (target_dbfs / 20) / rms)
    m = float(np.abs(out).max()) if out.size else 0.0
    if m > peak:
        out *= peak / m
    return out.astype(np.float32)


# A hangklónozó: egyszer betölti az XTTS-v2-t és kiszámolja a beszélő hanglenyomatát,
# utána minden mondat ugyanazon a hangon szól.
class Speaker:
    def __init__(self, model_name: str, ref_wav: Path, device: str = "cpu",
                 temperature: float = 0.65, top_p: float = 0.85,
                 repetition_penalty: float = 5.0, seed: int = 1234):
        os.environ.setdefault("COQUI_TOS_AGREED", "1")  # XTTS licenc: nem kereskedelmi célra
        import torch
        from TTS.api import TTS

        self.torch = torch
        self.seed = seed
        # Az XTTS-v2 betöltése a coqui-tts csomaggal (első futáskor kb. 1,9 GB letöltés).
        self.model = TTS(model_name).to(device).synthesizer.tts_model
        # Mintavételi beállítások: alacsony temperature és top_p → stabilabb, kevésbé torz hang.
        self.params = dict(temperature=temperature, top_p=top_p, top_k=50,
                           repetition_penalty=repetition_penalty, length_penalty=1.0)
        # Hanglenyomat (conditioning latent + speaker embedding) a hangmintából, egyszer.
        self.gpt_latent, self.spk_emb = self.model.get_conditioning_latents(
            audio_path=[str(ref_wav)], gpt_cond_len=30, max_ref_length=60)

    # Egy mondat magyarul a klónozott hangon; fix seed → ugyanarra a szövegre ugyanaz a hang.
    def say(self, text: str, out_wav: Path, language: str = "hu", speed: float = 1.0) -> Path:
        # Fix seed: ugyanarra a szövegre mindig ugyanaz a hang (reprodukálható teszt).
        self.torch.manual_seed(self.seed)  # ugyanarra a szövegre ugyanaz a hang (reprodukálható)
        # A tényleges generálás: tisztított szöveg + nyelv + hanglenyomat + tempó.
        out = self.model.inference(clean_text(text), language, self.gpt_latent, self.spk_emb,
                                   speed=speed, enable_text_splitting=False, **self.params)
        wav = out["wav"]
        wav = wav.detach().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav)
        # Utómunka: csendvágás és hangerő-kiegyenlítés, majd mentés 24 kHz-en.
        wav = normalize(trim_silence(wav.astype(np.float32).squeeze(), XTTS_SR))
        sf.write(str(out_wav), wav, XTTS_SR)
        return out_wav


# Hangminta összeállítása: a leghosszabb (1,5 mp feletti) beszédszakaszok a Demucs
# beszédsávjából, kb. 12 mp-ig, csendvágással és 0,25 mp szünettel közöttük.
def build_reference(vocals: Path, segments: list[dict], out_wav: Path, workdir: Path,
                    target_sec: float = 12.0) -> Path:
    """Hangminta a leghosszabb tiszta beszédszakaszokból (Demucs vocals sávból),
    csendvágással és hangerő-kiegyenlítéssel."""
    workdir.mkdir(parents=True, exist_ok=True)
    picked, total = [], 0.0
    # A leghosszabb szegmensekkel kezdünk, mert azokban a legtöbb a tiszta beszéd.
    for s in sorted(segments, key=lambda s: s["end"] - s["start"], reverse=True):
        d = s["end"] - s["start"]
        # 1,5 mp alatti darab túl rövid a hangmintához.
        if d < 1.5:
            continue
        picked.append(s)
        total += d
        if total >= target_sec:
            break
    # Ha nincs elég hosszú szegmens, az első hármat vesszük.
    if not picked:
        picked = segments[:3]
    parts, sr = [], 22050
    for i, s in enumerate(sorted(picked, key=lambda s: s["start"])):
        # Kivágjuk a szakaszt a Demucs beszédsávjából (ref_0.wav, ref_1.wav, ...).
        p = audio.cut(vocals, workdir / f"ref_{i}.wav", s["start"], s["end"])
        data, sr = sf.read(str(p), dtype="float32")
        parts.append(trim_silence(data, sr))
        parts.append(np.zeros(int(0.25 * sr), dtype=np.float32))
    # Összefűzzük, legfeljebb 20 mp-re vágjuk, és -20 dBFS-re normalizáljuk.
    ref = normalize(np.concatenate(parts)[: int(20 * sr)], -20.0)
    sf.write(str(out_wav), ref, sr)
    return out_wav
