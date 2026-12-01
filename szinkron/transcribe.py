"""2. AI-modell: Whisper (faster-whisper) – beszédfelismerés időbélyegekkel.
Ugyanezt a modellt használjuk a generált magyar hang visszahallgatására is
(szóidőzítés a feliratnak + érthetőség mérése)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path


# A Whisper-modell betöltése egyszer (gyorsítótárazva); CPU-n int8, GPU-n float16.
@lru_cache(maxsize=2)
def load(model_size: str, device: str):
    from faster_whisper import WhisperModel
    # CPU-n 8 bites egész számokkal fut (gyorsabb), GPU-n 16 bites lebegőpontossal.
    compute = "int8" if device == "cpu" else "float16"
    return WhisperModel(model_size, device=device, compute_type=compute)


# Beszédfelismerés a Demucs beszédsávján: VAD-szűrés (csendes részek kihagyása),
# szegmensek kezdő- és végidővel, és a felismert nyelv.
def transcribe(audio: Path, model_size: str = "small", device: str = "cpu",
               language: str | None = None) -> tuple[list[dict], str]:
    """Visszatérés: (szegmensek [{start, end, text}], felismert nyelv)."""
    model = load(model_size, device)
    segments, info = model.transcribe(
        # vad_filter: csendes részek kihagyása; beam_size=5: pontosabb keresés;
        # condition_on_previous_text=False: nem viszi tovább az előző hibáit (kevesebb hallucináció).
        str(audio), language=language, vad_filter=True, beam_size=5,
        condition_on_previous_text=False, word_timestamps=True,
    )
    out = []
    for s in segments:
        text = s.text.strip()
        if text:
            out.append({"start": round(s.start, 3), "end": round(s.end, 3), "text": text})
    return out, info.language


# Visszahallgatás: egy rövid magyar klip szószintű időbélyegei (a felirathoz és a WER-hez).
def words(audio: Path, model_size: str, device: str, language: str = "hu",
          prompt: str | None = None) -> tuple[list[tuple[float, float, str]], str]:
    """Szószintű időbélyegek egy rövid klipre. prompt: a várt szöveg (segít a felismerésnek)."""
    model = load(model_size, device)
    # Visszahallgatásnál magyarra kényszerítjük a nyelvet, és szószintű időbélyeget kérünk.
    segments, _ = model.transcribe(str(audio), language=language, word_timestamps=True,
                                   vad_filter=False, beam_size=5, initial_prompt=prompt,
                                   condition_on_previous_text=False)
    ws, text = [], []
    for s in segments:
        text.append(s.text.strip())
        for w in s.words or []:
            ws.append((float(w.start), float(w.end), w.word.strip()))
    return ws, " ".join(text)
