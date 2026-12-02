"""Kiértékelés egy feldolgozott videóra.

  python eval.py outputs/<videó neve> [--ref referencia.srt|.txt]

- Whisper pontosság: WER a kézzel készített referencia-átirathoz képest
- Időzítés: hány mondat fért bele gyorsítás nélkül / gyorsítással / nem fért bele,
  átlagos és maximális tempó, rövidítések száma
"""
import argparse
import json
import re
from pathlib import Path


# Kézi referencia-átirat beolvasása (.srt-ből csak a szöveg).
def read_ref(path: Path) -> str:
    txt = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".srt":
        lines = [l for l in txt.splitlines()
                 if l.strip() and not l.strip().isdigit() and "-->" not in l]
        txt = " ".join(lines)
    return txt


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", t.lower())).strip()


# Kiértékelés: Whisper WER a referenciához képest, és időzítési statisztika.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--ref", help="referencia átirat (.srt vagy .txt)")
    a = ap.parse_args()
    w = Path(a.workdir)
    segs = json.loads((w / "3_szegmensek.json").read_text(encoding="utf-8"))
    res = {}

    if a.ref:
        import jiwer
        hyp = " ".join(s["text"] for s in json.loads((w / "1_atirat.json").read_text())["segments"])
        res["WER"] = round(jiwer.wer(norm(read_ref(Path(a.ref))), norm(hyp)), 4)

    n = len(segs)
    speeds = [s["speed"] for s in segs]
    res.update({
        "szegmensek": n,
        "valtozatlan_tempo": sum(1 for v in speeds if v == 1.0),
        "gyorsitva": sum(1 for v in speeds if v > 1.0),
        "lassitva": sum(1 for v in speeds if v < 1.0),
        "nem_fert_bele": sum(1 for s in segs if not s["fits"]),
        "roviditett_forditas": sum(1 for s in segs if s.get("shortened")),
        "atlag_tempo": round(sum(speeds) / n, 3),
        "max_tempo": max(speeds),
        "atlag_karakter_arany_hu_per_eredeti": round(
            sum(len(s["hu"]) / max(1, len(s["text"])) for s in segs) / n, 3),
    })
    print(json.dumps(res, ensure_ascii=False, indent=2))
    (w / "kiertekeles.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
