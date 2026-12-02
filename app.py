"""Webes felület (Gradio).  Indítás:  python app.py  → http://127.0.0.1:7860"""
import html
import os
import queue
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import gradio as gr

from szinkron.config import Config
from szinkron.pipeline import run

OUT = Path("outputs")

# A feldolgozási lánc lépései: (cím, eszköz, AI-modell-e)
# A lépésjelzőn megjelenő 9 lépés: (cím, eszköz, AI-modell-e).
STEPS = [
    ("Letöltés", "yt-dlp", False),
    ("Hang kinyerése", "ffmpeg", False),
    ("Szétválasztás", "Demucs", True),
    ("Beszédfelismerés", "Whisper", True),
    ("Fordítás", "LLM / NLLB", True),
    ("Magyar hang", "XTTS-v2", True),
    ("Visszahallgatás", "Whisper", True),
    ("Keverés", "numpy", False),
    ("Videó", "ffmpeg + libass", False),
]


# ---------------------------------------------------------------- HTML-darabok

# Fejléc HTML-je az AI-modellek címkéivel.
def hero_html() -> str:
    tools = dict.fromkeys(tool for _, tool, ai in STEPS if ai)  # sorrendtartó, ismétlés nélkül
    chips = "".join(f'<span class="chip ai">{t}</span>' for t in tools)
    return f"""
<div class="hero">
  <div class="hero-kicker">NJE · Mesterséges intelligencia projekt</div>
  <h1>Szinkron<span class="dot">.</span></h1>
  <p class="hero-sub">Idegen nyelvű videóból magyar szinkron, az eredeti beszélő hangján,
  a háttérzene megtartásával és szavanként megjelenő felirattal.</p>
  <div class="hero-chips">{chips}</div>
</div>"""


# A lépésjelző HTML-je: kész lépés sárga, futó lépés villog, hiba piros.
def steps_html(current: int = -1, msg: str = "", state: str = "idle", elapsed: float = 0.0) -> str:
    """state: idle | run | done | error"""
    items = []
    for i, (title, tool, ai) in enumerate(STEPS):
        if state == "done" or i < current:
            cls = "done"
        elif i == current:
            cls = "error" if state == "error" else "active"
        else:
            cls = "todo"
        badge = '<span class="ai-badge">AI</span>' if ai else ""
        items.append(
            f'<li class="step {cls}"><span class="num">{i}</span>'
            f'<span class="txt"><b>{title}</b><small>{tool}{badge}</small></span></li>'
        )
    if state == "idle":
        head = '<span class="status idle">Várakozás</span>'
        line = "Adj meg egy linket vagy videót, és indítsd el a szinkronizálást."
    elif state == "run":
        head = f'<span class="status run"><i></i>Fut · {elapsed:.0f} mp</span>'
        line = html.escape(msg)
    elif state == "done":
        head = f'<span class="status done">Kész · {elapsed:.0f} mp</span>'
        line = "A szinkronos videó elkészült."
    else:
        head = '<span class="status error">Hiba</span>'
        line = html.escape(msg)
    return f"""
<div class="progress-card">
  <div class="progress-head"><span class="label">Feldolgozás</span>{head}</div>
  <ol class="steps">{''.join(items)}</ol>
  <div class="progress-msg {state}">{line}</div>
</div>"""


# Összesítő kártyák a riportból (hossz, szegmensek, érthetőség = 1 - WER, futási idő).
def stats_html(rep: dict | None) -> str:
    if not rep:
        return ""
    wer = rep.get("magyar_hang_ertheto_wer")
    clarity = f"{max(0.0, 1 - wer) * 100:.0f}%" if wer is not None else "–"
    runtime = sum((rep.get("futasi_ido_s") or {}).values())
    cards = [
        ("Hossz", f'{rep.get("hossz_s", 0):.0f} mp'),
        ("Szegmens", rep.get("szegmensek", "–")),
        ("Forrásnyelv", str(rep.get("nyelv", "–")).upper()),
        ("Fordító", str(rep.get("fordito", "–")).upper()),
        ("Érthetőség", clarity),
        ("Átlagos tempó", f'{rep.get("atlagos_tempo", 1):.2f}×'),
        ("Nem fért bele", rep.get("nem_fert_bele", 0)),
        ("Futási idő", f"{runtime / 60:.1f} perc"),
    ]
    inner = "".join(f'<div class="stat"><small>{k}</small><b>{html.escape(str(v))}</b></div>'
                    for k, v in cards)
    return f'<div class="stats">{inner}</div>'


# ---------------------------------------------------------------- feldolgozás

# A gomb megnyomására fut: külön szálon elindítja a pipeline.run()-t,
# a sorból (queue) olvassa az üzeneteket, és folyamatosan frissíti a felületet.
def dub(link, upload, whisper_size, use_demucs, keep_orig, burn_subs):
    # Bemenet: a beírt link, ha van, különben a feltöltött fájl útvonala.
    source = (link or "").strip() or (upload if isinstance(upload, str) else getattr(upload, "name", None))
    if not source:
        raise gr.Error("Adj meg egy YouTube-linket vagy tölts fel egy videót.")
    cfg = Config()
    cfg.whisper_model = whisper_size
    cfg.burn_subtitles = burn_subs
    # Üzenetsor: a feldolgozó szál ide teszi a lépésüzeneteket, a felület innen olvassa.
    q: queue.Queue = queue.Queue()
    box: dict = {}

    # Ez fut külön szálon, hogy a felület közben ne fagyjon le.
    def worker():
        try:
            box["res"] = run(source, OUT, cfg, separate=use_demucs, keep_original=keep_orig,
                             progress=q.put)
        except Exception as e:  # a hibát a felületen és a Terminálban is mutatjuk
            traceback.print_exc()
            box["err"] = e
        finally:
            q.put(None)

    t0 = time.time()
    threading.Thread(target=worker, daemon=True).start()
    log: list[str] = []
    current, last = 0, "Indítás…"
    while True:
        try:
            # Másodpercenként frissítünk akkor is, ha nincs új üzenet (eltelt idő számláló).
            msg = q.get(timeout=1.0)
        except queue.Empty:  # másodpercenként frissítjük az eltelt időt
            yield steps_html(current, last, "run", time.time() - t0), None, gr.update(visible=False), "", None, "\n".join(log)
            continue
        if msg is None:
            break
        log.append(f"[{time.time() - t0:6.0f} mp] {msg}")
        # Az üzenet elejéből ('5/8 ...') tudjuk, melyik lépés fut, ezt jelöli a lépésjelző.
        if m := re.match(r"\s*(\d)/8", msg):
            current = int(m.group(1))
        last = msg
        yield steps_html(current, last, "run", time.time() - t0), None, gr.update(visible=False), "", None, "\n".join(log)

    # Hiba esetén pirosra váltjuk a lépést, és hibaüzenetet dobunk a felületen.
    if "err" in box:
        e = box["err"]
        text = f"{type(e).__name__}: {e}".split("\n")[0]
        log.append(f"HIBA: {type(e).__name__}: {e}")
        yield steps_html(current, text, "error"), None, gr.update(visible=False), "", None, "\n".join(log)
        raise gr.Error(f"{text} (részletek a Terminálban)")

    r = box["res"]
    yield (steps_html(len(STEPS), "", "done", time.time() - t0), str(r["video"]), gr.update(value=str(r["srt"]), visible=True),
           stats_html(r["report"]), r["report"], "\n".join(log))


# ---------------------------------------------------------------- megjelenés

# Megjelenés: sötét téma sárga kiemeléssel.
theme = gr.themes.Base(
    primary_hue=gr.themes.colors.amber,
    neutral_hue=gr.themes.colors.stone,
    font=[gr.themes.GoogleFont("Geist"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("Geist Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_md,
)
_C = dict(
    body_background_fill="#0e0d0c",
    body_text_color="#ece7df",
    body_text_color_subdued="#9a948b",
    background_fill_primary="#171513",
    background_fill_secondary="#1d1b18",
    block_background_fill="#171513",
    block_border_color="#2a2723",
    block_label_background_fill="#1d1b18",
    block_label_text_color="#9a948b",
    block_title_text_color="#ece7df",
    block_shadow="none",
    border_color_primary="#2a2723",
    input_background_fill="#100f0d",
    input_border_color="#2f2b27",
    color_accent_soft="#3a2e12",
    button_primary_background_fill="#f5c518",
    button_primary_background_fill_hover="#ffd84a",
    button_primary_text_color="#14110a",
    button_secondary_background_fill="#24211d",
    button_secondary_text_color="#ece7df",
    checkbox_background_color_selected="#f5c518",
    checkbox_border_color_selected="#f5c518",
    checkbox_label_background_fill="#1d1b18",
    checkbox_label_background_fill_selected="#2a2412",
    checkbox_label_text_color_selected="#f5c518",
    table_even_background_fill="#12100e",
    table_odd_background_fill="#12100e",
    table_border_color="#2a2723",
)
# világos és sötét rendszertémában is ugyanaz a stúdiós, sötét megjelenés
theme = theme.set(**_C, **{f"{k}_dark": v for k, v in _C.items()})

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&display=swap" rel="stylesheet">
"""

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; padding-top: 8px !important; }
footer { opacity: .35; }

/* fejléc */
.hero { padding: 40px 4px 28px; border-bottom: 1px solid #2a2723; margin-bottom: 8px; }
.hero-kicker { font-size: 12px; letter-spacing: .14em; text-transform: uppercase; color: #9a948b; }
.hero h1 { font-family: 'Instrument Serif', Georgia, serif; font-weight: 400; font-size: 76px;
           line-height: 1; margin: 10px 0 14px; color: #ece7df; letter-spacing: -.01em; }
.hero h1 .dot { color: #f5c518; }
.hero-sub { max-width: 620px; font-size: 16px; line-height: 1.55; color: #b9b2a7; margin: 0; }
.hero-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px; }
.chip { font-family: 'Geist Mono', ui-monospace, monospace; font-size: 12px; padding: 5px 10px;
        border: 1px solid #34302b; border-radius: 999px; color: #cfc8bd; }
.chip.ai { border-color: #5a4710; color: #f5c518; background: #1c170a; }

/* panelek */
#in-panel, #out-panel { background: #171513 !important; border: 1px solid #2a2723 !important;
         border-radius: 14px !important; padding: 18px !important; gap: 14px !important; }
.panel-title { font-size: 12px; letter-spacing: .14em; text-transform: uppercase; color: #9a948b;
               margin: 2px 0 2px; }
#go-btn { font-size: 16px !important; font-weight: 600 !important; padding: 14px !important;
          border-radius: 10px !important; }
#go-btn:hover { box-shadow: 0 0 0 4px rgba(245,197,24,.15); }

/* lépésjelző */
.progress-card { display: flex; flex-direction: column; gap: 14px; }
.progress-head { display: flex; justify-content: space-between; align-items: center; }
.progress-head .label { font-size: 12px; letter-spacing: .14em; text-transform: uppercase; color: #9a948b; }
.status { font-family: 'Geist Mono', ui-monospace, monospace; font-size: 12px; padding: 4px 10px;
          border-radius: 999px; border: 1px solid #34302b; color: #b9b2a7; display: inline-flex;
          align-items: center; gap: 8px; }
.status.run { color: #f5c518; border-color: #5a4710; }
.status.run i { width: 7px; height: 7px; border-radius: 50%; background: #f5c518;
                animation: pulse 1.2s ease-in-out infinite; }
.status.done { color: #7fd49a; border-color: #2b5a3a; }
.status.error { color: #ff8a7a; border-color: #6b2b24; }
@keyframes pulse { 50% { opacity: .25; } }
.steps { list-style: none; margin: 0; padding: 0; display: grid;
         grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
.step { display: flex; align-items: center; gap: 10px; padding: 10px; border-radius: 10px;
        border: 1px solid #2a2723; background: #12100e; transition: all .25s ease; }
.step .num { flex: none; width: 24px; height: 24px; border-radius: 50%; display: grid; place-items: center;
             font-family: 'Geist Mono', ui-monospace, monospace; font-size: 11px;
             border: 1px solid #3a352f; color: #8d867c; }
.step .txt { display: flex; flex-direction: column; min-width: 0; }
.step b { font-size: 13px; font-weight: 500; color: #8d867c; white-space: nowrap; overflow: hidden;
          text-overflow: ellipsis; }
.step small { font-size: 11px; color: #6c665e; display: flex; align-items: center; gap: 6px; }
.ai-badge { font-size: 9px; font-weight: 700; letter-spacing: .06em; padding: 1px 5px; border-radius: 4px;
            background: #2a2412; color: #c9a42a; }
.step.done .num { background: #f5c518; border-color: #f5c518; color: #14110a; }
.step.done b { color: #d9d2c7; }
.step.active { border-color: #f5c518; background: #1c170a; box-shadow: 0 0 0 3px rgba(245,197,24,.08); }
.step.active .num { border-color: #f5c518; color: #f5c518; animation: pulse 1.2s ease-in-out infinite; }
.step.active b { color: #ece7df; }
.step.error { border-color: #ff8a7a; background: #1f100d; }
.step.error .num { border-color: #ff8a7a; color: #ff8a7a; }
.progress-msg { font-family: 'Geist Mono', ui-monospace, monospace; font-size: 13px; color: #b9b2a7;
                padding: 10px 12px; border-radius: 8px; background: #100f0d; border: 1px solid #24211d;
                min-height: 20px; }
.progress-msg.error { color: #ff8a7a; border-color: #6b2b24; }
.progress-msg.done { color: #7fd49a; }

/* összesítő */
.stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }
.stat { padding: 12px; border-radius: 10px; background: #12100e; border: 1px solid #2a2723; }
.stat small { display: block; font-size: 11px; color: #8d867c; margin-bottom: 4px; }
.stat b { font-family: 'Instrument Serif', Georgia, serif; font-weight: 400; font-size: 26px; color: #ece7df; }

@media (max-width: 820px) {
  .hero h1 { font-size: 54px; }
  .steps { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
"""

# ---------------------------------------------------------------- elrendezés

# A felület elrendezése: bal oldalt bemenet és beállítások, jobb oldalt eredmények.
with gr.Blocks(title="Szinkron · AI szinkronizáló") as demo:
    gr.HTML(hero_html())
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_id="in-panel"):
            gr.HTML('<div class="panel-title">Bemenet</div>')
            with gr.Tabs():
                with gr.Tab("YouTube-link"):
                    link = gr.Textbox(show_label=False, placeholder="https://youtu.be/…", lines=1)
                with gr.Tab("Videófájl"):
                    upload = gr.File(show_label=False, file_types=["video"])
            with gr.Accordion("Beállítások", open=False):
                whisper_size = gr.Radio(["base", "small", "medium", "large-v3-turbo"],
                                        value=Config().whisper_model, label="Whisper modell",
                                        info="Nagyobb modell = pontosabb átirat, de lassabb futás.")
                use_demucs = gr.Checkbox(True, label="Háttérzene megtartása (Demucs)")
                keep_orig = gr.Checkbox(True, label="Eredeti hang 2. hangsávként")
                burn_subs = gr.Checkbox(True, label="Sárga magyar felirat a képen")
            btn = gr.Button("Szinkronizálás indítása", variant="primary", elem_id="go-btn")
            gr.Markdown("Rövid, 1–3 perces, egy beszélős klipekkel működik a legjobban. "
                        "Macen CPU-n egy perc videó kb. 5–15 perc.")
        with gr.Column(scale=7, elem_id="out-panel"):
            progress = gr.HTML(steps_html())
            video = gr.Video(label="Magyar szinkronos videó", interactive=False, height=380)
            stats = gr.HTML("")
            srt = gr.File(label="Magyar felirat (.srt)", visible=False)
            with gr.Accordion("Napló és riport", open=False):
                log = gr.Textbox(show_label=False, lines=10, max_lines=20)
                report = gr.JSON(label="riport.json")

    # A gomb összekötése a dub függvénnyel: bemenetek → kimenetek (lépésjelző, videó, SRT, kártyák, riport, napló).
    btn.click(dub, [link, upload, whisper_size, use_demucs, keep_orig, burn_subs],
              [progress, video, srt, stats, report, log], show_progress="hidden")

if __name__ == "__main__":
    in_colab = "google.colab" in sys.modules or os.path.exists("/content")
    demo.queue().launch(share=in_colab or bool(os.environ.get("SHARE")), debug=in_colab,
                        theme=theme, css=CSS, head=HEAD)
