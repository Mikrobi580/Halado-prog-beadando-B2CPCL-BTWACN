# AI szinkronizáló videókhoz

Idegen nyelvű videóból (fájl vagy YouTube-link) magyar szinkronos videót készít
az eredeti beszélő klónozott hangján, a háttérzene megtartásával.

**Készítették:** Nagy Róbert (B2CPCL), Csordás Bence (BTWACN) – Neumann János Egyetem, GAMF  
**Dokumentáció:** [`docs/Projektdokumentacio.docx`](docs/Projektdokumentacio.docx)

## A feldolgozási lánc

| # | Lépés | Eszköz | AI? |
|---|-------|--------|-----|
| 0 | Videó beszerzése | yt-dlp / helyi fájl | – |
| 1 | Hang kinyerése | ffmpeg | – |
| 2 | Beszéd és háttér szétválasztása | **Demucs (htdemucs)** | ✔ |
| 3 | Beszédfelismerés időbélyegekkel | **Whisper (faster-whisper)** | ✔ |
| 4 | Fordítás magyarra karakterkerettel | **LLM (Claude / GPT)**, tartalék: **NLLB-200** | ✔ |
| 5 | Magyar hang klónozott hangon | **XTTS-v2** | ✔ |
| 6 | Időzítés-illesztés (XTTS-tempó, ffmpeg-tempó, rövidíttetés) | saját kód (`align.py`) | – |
| 7 | Magyar hang visszahallgatása: szóidőzítés + érthetőség (WER) | **Whisper** | ✔ |
| 8 | Sárga, szavanként megjelenő felirat | saját kód (`subtitles.py`) + libass | – |
| 9 | Keverés háttér-halkítással + videó összeállítása | numpy + ffmpeg | – |

A modellek egymás kimenetére épülnek: a Demucs tiszta beszédsávjából dolgozik a Whisper
és ebből készül a hangminta is; a Whisper időbélyegeiből számoljuk a fordítás karakterkeretét;
a TTS kimenetének hosszából dől el, kell-e gyorsítani vagy rövidebb fordítást kérni az LLM-től.

## Telepítés (Mac, Apple Silicon)

```bash
brew install ffmpeg python@3.11
cd ~/Documents/ai-szinkron
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Fordításhoz (erősen ajánlott) egy API-kulcs kell, különben a gyengébb NLLB fut helyben.
Hozz létre a projektmappában egy `.env` fájlt (nem kerül fel sehova):

```
ANTHROPIC_API_KEY=sk-ant-...
# vagy: OPENAI_API_KEY=sk-...
```

Az első futás letölti a modelleket (kb. 3–4 GB).

## Telepítés és futtatás Windowson

1. Csomagold ki a mappát, pl. ide: `C:\Users\<neved>\Documents\ai-szinkron`.
2. Dupla kattintás a **`telepites.bat`**-ra. Ha hiányzik az ffmpeg vagy a Python 3.11,
   winget-tel feltelepíti, ilyenkor az ablak bezárása után még egyszer el kell indítani.
   NVIDIA videókártyánál magától a gyorsabb, CUDA-s PyTorch-ot rakja fel.
3. Indítás: dupla kattintás az **`inditas.bat`**-ra, a felület a http://127.0.0.1:7860 címen nyílik meg.

API-kulcshoz nevezd át a `.env.pelda` fájlt `.env`-re, és töltsd ki.
Kézzel, PowerShellből: `.venv\Scripts\activate`, majd `python app.py`.

## Futtatás

```bash
python app.py                                   # webes felület: http://127.0.0.1:7860
python -m szinkron samples/proba.mp4            # parancssor
python -m szinkron "https://youtu.be/..." --whisper base --no-separate   # gyors próba
python eval.py outputs/<videó neve> --ref referencia.srt                # kiértékelés
python -m pytest tests                          # unit tesztek
```

Macen CPU-n fut: egy 1 perces klip nagyjából 5–15 perc. Gyorsabb a Google Colab GPU-ja
(`--device cuda`).

## Kimenetek (`outputs/<videó>/`)

- `<videó>_magyar.mp4` – kész videó (2. hangsáv: eredeti)
- `magyar.srt` – magyar felirat
- `1_atirat.json`, `2_forditas.json`, `3_szegmensek.json` – köztes eredmények
  (a dokumentációhoz és a hibakereséshez)
- `riport.json`, `kiertekeles.json` – statisztika és futási idők

## Projektstruktúra

```
szinkron/
  download.py   0. bemenet (yt-dlp)
  audio.py      ffmpeg-műveletek, tempóváltás, keverés
  separate.py   Demucs
  transcribe.py Whisper
  translate.py  LLM / NLLB fordítás, rövidíttetés
  tts.py        XTTS-v2, hangminta összeállítása
  align.py      időzítés (saját algoritmus)
  subtitles.py  szószintű, sárga égetett felirat (ASS)
  pipeline.py   a teljes lánc
app.py          Gradio felület
eval.py         kiértékelés
tests/          unit tesztek
```

## Korlátok, megjegyzések

- Egy beszélőre van hangolva (beszélő-szétválasztás nincs).
- Gyors vagy átfedő beszédnél a magyar szöveg nem mindig fér bele; ilyenkor max. 1,3×
  gyorsítás, majd rövidebb fordítás, végső esetben lecsengetéses vágás.
- Az XTTS-v2 licence csak nem kereskedelmi felhasználást enged.
- Csak saját, Creative Commons vagy engedélyezett videókat használjatok, a kimenetet ne
  töltsétek fel.
