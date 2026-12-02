"""Parancssori használat:  python -m szinkron <videó vagy YouTube-link> [opciók]"""
import argparse
import json
from pathlib import Path

from .config import Config
from .pipeline import run


def main() -> None:
    ap = argparse.ArgumentParser(description="AI szinkronizáló videókhoz")
    ap.add_argument("source", help="videófájl útvonala vagy YouTube-link")
    ap.add_argument("-o", "--out", default="outputs", help="kimeneti mappa")
    ap.add_argument("--whisper", default=None, help="Whisper modellméret (tiny/base/small/medium)")
    ap.add_argument("--src-lang", default=None, help="forrásnyelv kódja, pl. en (alap: automatikus)")
    ap.add_argument("--no-separate", action="store_true", help="Demucs kihagyása")
    ap.add_argument("--device", default=None, help="cpu vagy cuda")
    a = ap.parse_args()

    cfg = Config()
    if a.whisper:
        cfg.whisper_model = a.whisper
    if a.src_lang:
        cfg.source_lang = a.src_lang
    if a.device:
        cfg.device = a.device
    res = run(a.source, Path(a.out), cfg, separate=not a.no_separate)
    print(json.dumps(res["report"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
