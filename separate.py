"""1. AI-modell: Demucs – beszéd és háttér (zene, zaj) szétválasztása."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


# A Demucs külön folyamatként fut: --two-stems=vocals → vocals.wav (beszéd) és no_vocals.wav (háttér).
def separate(audio_wav: Path, outdir: Path, model: str = "htdemucs", device: str = "cpu") -> tuple[Path, Path]:
    """Visszatérés: (vocals.wav, no_vocals.wav)."""
    cmd = [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", model,
           "-d", device, "-o", str(outdir), str(audio_wav)]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError("Demucs hiba:\n" + res.stderr[-2000:])
    stem_dir = outdir / model / audio_wav.stem
    return stem_dir / "vocals.wav", stem_dir / "no_vocals.wav"
