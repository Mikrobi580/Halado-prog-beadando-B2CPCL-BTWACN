"""3. AI-modell: fordítás magyarra, időkerettel.

Elsődlegesen LLM (Anthropic vagy OpenAI API), mert annak meg tudjuk mondani,
hogy a mondat férjen bele az eredeti időablakba. Ha nincs API-kulcs,
tartalékként a helyben futó NLLB-200 modellt használjuk.
"""
from __future__ import annotations

import json
import os
import re

LANG_NAMES = {"hu": "magyar", "en": "angol", "de": "német", "fr": "francia", "es": "spanyol"}

NLLB_CODES = {
    "en": "eng_Latn", "de": "deu_Latn", "fr": "fra_Latn", "es": "spa_Latn", "it": "ita_Latn",
    "pt": "por_Latn", "nl": "nld_Latn", "pl": "pol_Latn", "ru": "rus_Cyrl", "uk": "ukr_Cyrl",
    "tr": "tur_Latn", "ja": "jpn_Jpan", "ko": "kor_Hang", "zh": "zho_Hans", "hu": "hun_Latn",
}

# Az LLM rendszerpromptja: szabályok a szinkronfordításhoz (kontextus, élőbeszéd,
# szakszavak, karakterkeret, szegmensszám megtartása, számok betűvel), JSON-kimenet.
SYSTEM_PROMPT = (
    "Profi magyar szinkronfordító vagy. Egy videó beszédszegmenseit fordítod {target} "
    "nyelvre, a fordítást egy szintetikus hang fogja felolvasni. Szabályok:\n"
    "1. A forrásszöveg automatikus beszédfelismerésből jön, lehetnek benne félrehallott "
    "szavak, hiányzó írásjelek. A teljes szöveg kontextusa alapján értsd meg, mit akart "
    "mondani a beszélő, és azt fordítsd.\n"
    "2. Ne szó szerint fordíts, hanem úgy, ahogy egy magyar ember ugyanezt élőszóban "
    "mondaná. A stílus, a hangulat és a megszólítás (tegezés/magázás) kövesse az eredetit.\n"
    "3. Szakkifejezéseket, szlenget a magyarban ténylegesen használt formában add vissza; "
    "ha a magyarban is az angol szót használják, hagyd meg. Tulajdonneveket, márkákat, "
    "felhasználóneveket ne fordíts le.\n"
    "4. Minden szegmensnél van karakterkeret (max_chars), mert a mondatnak bele kell férnie "
    "az eredeti időtartamba. NE lépd túl: inkább fogalmazz tömörebben, hagyd el a "
    "töltelékszavakat, de a lényeg maradjon meg.\n"
    "5. A szegmensek számát és sorrendjét tartsd meg, ne vonj össze és ne bonts szét semmit.\n"
    "6. Számokat, mértékegységeket, rövidítéseket írd ki betűvel, úgy, ahogy kimondanád. "
    "Ne használj gondolatjelet, idézőjelet, zárójelet, emojit.\n"
    "Csak JSON-t adj vissza ebben a formában: [{{\"id\": 0, \"text\": \"...\"}}, ...]"
)


# Karakterkeret: időablak (mp) × átlagos beszédtempó (15 karakter/mp), minimum 8.
def char_budget(seconds: float, chars_per_sec: float) -> int:
    return max(8, int(seconds * chars_per_sec))


# ---------------------------------------------------------------- LLM hívás
# Melyik LLM-et használjuk: az alapján, melyik API-kulcs van beállítva a .env-ben.
def _llm_provider() -> str | None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return None


# Egy LLM-hívás (Anthropic vagy OpenAI), a válasz szövegét adja vissza.
def _llm_call(system: str, user: str, model: str) -> str:
    provider = _llm_provider()
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=model or "claude-haiku-5-5", max_tokens=8000, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model=model or "gpt-4o-mini",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""
    raise RuntimeError("Nincs LLM API-kulcs (ANTHROPIC_API_KEY vagy OPENAI_API_KEY).")


# A modell válaszából kivágja a JSON-tömböt (akkor is, ha ```json blokkban jön).
def parse_json_list(raw: str) -> list:
    """Kiszedi a JSON-tömböt a modell válaszából (akkor is, ha ```json blokkban van)."""
    m = re.search(r"\[.*\]", raw, flags=re.S)
    if not m:
        raise ValueError("A modell nem adott vissza JSON-tömböt:\n" + raw[:500])
    return json.loads(m.group(0))


# Fordítás LLM-mel 40-es csomagokban; minden szegmens megkapja a saját max_chars keretét,
# a teljes szöveget kontextusként. Ha valamelyik fordítás hiányzik a válaszból, hibát dobunk.
def translate_llm(segments: list[dict], src: str, target: str, cps: float, model: str,
                  batch: int = 40) -> list[str]:
    # A célnyelv nevét ('magyar') beírjuk a promptba.
    system = SYSTEM_PROMPT.format(target=LANG_NAMES.get(target, target))
    # A teljes szöveg (max. 6000 karakter) kontextusnak, hogy a félbevágott mondatokat is értse.
    full_context = " ".join(s["text"] for s in segments)[:6000]
    result: list[str] = []
    for b in range(0, len(segments), batch):
        chunk = segments[b:b + batch]
        # Minden szegmens: sorszám, eredeti szöveg és a saját karakterkerete.
        items = [{"id": i, "text": s["text"],
                  "max_chars": char_budget(s["slot"], cps)} for i, s in enumerate(chunk)]
        user = (f"Forrásnyelv: {src}. A teljes szöveg kontextusnak:\n{full_context}\n\n"
                f"Fordítandó szegmensek:\n{json.dumps(items, ensure_ascii=False)}")
        # A válaszból JSON-tömb: [{id, text}, ...].
        data = parse_json_list(_llm_call(system, user, model))
        by_id = {int(d["id"]): d["text"].strip() for d in data}
        # Ellenőrzés: minden szegmenshez jött-e fordítás; ha nem, hiba (nem csúszhat el a sorrend).
        missing = [i for i in range(len(chunk)) if i not in by_id]
        if missing:
            raise ValueError(f"Hiányzó fordítások: {missing}")
        result += [by_id[i] for i in range(len(chunk))]
    return result


# Ha a magyar hang nem fért bele: az LLM rövidebbre fogalmazza a mondatot.
def shorten_llm(text: str, original: str, max_chars: int, target: str, model: str) -> str:
    system = (f"Szinkronfordító vagy. Fogalmazd át a {LANG_NAMES.get(target, target)} mondatot "
              f"úgy, hogy legfeljebb {max_chars} karakter legyen, a jelentés maradjon meg, "
              "és természetesen hangozzon. Csak az új mondatot add vissza.")
    user = f"Eredeti: {original}\nJelenlegi fordítás ({len(text)} karakter): {text}"
    return _llm_call(system, user, model).strip().strip('"')


# ---------------------------------------------------------------- NLLB tartalék
# NLLB tartalék fordító (helyben fut, API-kulcs nélkül). A betöltött modellt megjegyezzük.
_nllb_cache: dict = {}


def translate_nllb(texts: list[str], src: str, target: str, model_name: str, device: str) -> list[str]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    # Az NLLB saját nyelvkódokat használ (pl. eng_Latn → hun_Latn).
    src_code = NLLB_CODES.get(src, "eng_Latn")
    tgt_code = NLLB_CODES.get(target, "hun_Latn")
    if model_name not in _nllb_cache:
        tok = AutoTokenizer.from_pretrained(model_name)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        _nllb_cache[model_name] = (tok, mdl)
    tok, mdl = _nllb_cache[model_name]
    tok.src_lang = src_code
    out = []
    for i in range(0, len(texts), 16):
        enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True).to(device)
        # 16 mondatos csomagokban fordítunk; forced_bos_token_id kényszeríti a magyar kimenetet.
        gen = mdl.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(tgt_code), max_length=256)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


# ---------------------------------------------------------------- belépési pont
# Belépési pont: LLM, ha van API-kulcs, különben NLLB.
def translate(segments: list[dict], src: str, cfg) -> tuple[list[str], str]:
    """Visszatérés: (fordítások, használt motor neve)."""
    if _llm_provider():
        return translate_llm(segments, src, cfg.target_lang, cfg.chars_per_sec, cfg.llm_model), \
            engine_name(cfg)
    texts = [s["text"] for s in segments]
    return translate_nllb(texts, src, cfg.target_lang, cfg.nllb_model, cfg.device), "nllb"


def engine_name(cfg) -> str:
    p = _llm_provider()
    return f"llm:{p}" if p else "nllb"


# Rövidíttetni csak LLM-mel tudunk.
def can_shorten() -> bool:
    return _llm_provider() is not None
