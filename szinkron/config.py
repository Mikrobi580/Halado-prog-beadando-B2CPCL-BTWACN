"""Közös beállítások. Környezeti változókkal vagy a projekt .env fájljával felülírhatók."""
import os
from dataclasses import dataclass, field
from pathlib import Path


# A .env fájl beolvasása (API-kulcsok, DEVICE), hogy ne kelljen mindig exportálni.
def load_dotenv(path: Path = Path(__file__).resolve().parents[1] / ".env") -> None:
    """Egyszerű .env-betöltő (KULCS=érték soronként), hogy az API-kulcsot ne kelljen
    mindig exportálni. A .env a .gitignore-ban van, nem kerül fel sehova."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()


def _env(name, default):
    return os.environ.get(name, default)


def _default_device():
    return _env("DEVICE", "cpu")


# Minden beállítás egy helyen: modellek, nyelvek, hangminőség, időzítési határok, keverés.
@dataclass
class Config:
    device: str = field(default_factory=_default_device)   # "cpu" vagy "cuda"

    # Modellek – GPU-n a nagyobb, pontosabb változatok az alapértelmezettek
    whisper_model: str = field(default_factory=lambda: _env(
        "WHISPER_MODEL", "large-v3-turbo" if _default_device() == "cuda" else "small"))
    align_whisper_model: str = "base"   # a magyar klipek szóidőzítéséhez elég a kicsi
    demucs_model: str = "htdemucs"
    tts_model: str = "tts_models/multilingual/multi-dataset/xtts_v2"
    nllb_model: str = field(default_factory=lambda: _env(
        "NLLB_MODEL", "facebook/nllb-200-distilled-1.3B" if _default_device() == "cuda"
        else "facebook/nllb-200-distilled-600M"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", ""))

    # Nyelvek
    source_lang: str | None = None   # None = automatikus felismerés
    target_lang: str = "hu"

    # XTTS hangminőség
    tts_temperature: float = 0.65   # alacsonyabb = stabilabb, kevesebb „furcsa” hang
    tts_top_p: float = 0.85
    tts_repetition_penalty: float = 5.0
    xtts_max_speed: float = 1.25    # a modell saját (természetesebb) gyorsítása eddig
    seed: int = 1234

    # Időzítés
    max_speedup: float = 1.20       # utólagos ffmpeg-gyorsítás az XTTS-é UTÁN
    min_speed: float = 0.92
    gap_margin: float = 0.08
    chars_per_sec: float = 15.0
    max_shorten_attempts: int = 2

    # Keverés
    sample_rate: int = 44100
    voice_gain_db: float = 0.0
    background_gain_db: float = -3.0
    duck_db: float = -7.0           # ennyivel halkul a háttér, amíg beszéd szól

    # Felirat
    burn_subtitles: bool = True
