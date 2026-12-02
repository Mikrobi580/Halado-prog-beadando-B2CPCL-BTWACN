import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from szinkron import align
from szinkron.audio import atempo_chain
from szinkron.translate import parse_json_list, char_budget


def test_merge_short_joins_tiny_neighbours():
    segs = [{"start": 0.0, "end": 0.8, "text": "Hi."},
            {"start": 0.9, "end": 3.0, "text": "How are you?"},
            {"start": 5.0, "end": 8.0, "text": "Fine."}]
    out = align.merge_short(segs)
    assert len(out) == 2
    assert out[0] == {"start": 0.0, "end": 3.0, "text": "Hi. How are you?"}


def test_slots_never_overlap_next_segment():
    segs = [{"start": 0.0, "end": 2.0, "text": "a"}, {"start": 2.5, "end": 4.0, "text": "b"}]
    out = align.add_slots(segs, total_duration=10.0, margin=0.1)
    assert out[0]["slot"] == 2.4
    assert out[1]["slot"] == 3.0          # utolsó: max_extra=1.5 → 4.0+1.5-2.5


def test_slot_at_least_original_length():
    segs = [{"start": 0.0, "end": 2.0, "text": "a"}, {"start": 1.95, "end": 3.0, "text": "b"}]
    assert align.add_slots(segs, 5.0)[0]["slot"] == 2.0


def test_plan_speed_cases():
    assert align.plan_speed(2.0, 2.0, 2.5) == (1.0, True)          # belefér
    assert align.plan_speed(3.0, 2.0, 2.5) == (1.2, True)          # gyorsítás kell
    sp, fits = align.plan_speed(4.0, 2.0, 2.5, max_speedup=1.3)    # nem fér bele
    assert sp == 1.3 and fits is False
    assert align.plan_speed(1.0, 2.0, 2.5, min_speed=0.92) == (0.92, True)  # lassítás korlátja


def test_atempo_chain_ranges():
    assert atempo_chain(1.2) == "atempo=1.2000"
    assert atempo_chain(3.0).count("atempo") == 2


def test_srt_format():
    srt = align.to_srt([{"start": 61.5, "end": 63.25, "hu": "Szia!"}])
    assert "00:01:01,500 --> 00:01:03,250" in srt


def test_parse_json_list_from_codeblock():
    raw = 'Íme:\n```json\n[{"id": 0, "text": "Szia"}]\n```'
    assert parse_json_list(raw) == [{"id": 0, "text": "Szia"}]


def test_char_budget_minimum():
    assert char_budget(0.2, 15) == 8
    assert char_budget(2.0, 15) == 30


# ---------------------------------------------------------------- felirat, hang
from szinkron import subtitles
from szinkron.tts import clean_text
from szinkron.audio import duck_envelope
from szinkron.translate import SYSTEM_PROMPT


def test_map_word_times_follows_asr_timeline():
    asr = [(0.10, 0.50, "Szia"), (0.60, 1.20, "világ")]
    out = subtitles.map_word_times("Szia világ!", asr, 1.5)
    assert out[0][0] == 0.10 and abs(out[1][1] - 1.20) < 1e-6
    assert out[0][1] <= out[1][0] + 0.11


def test_map_word_times_linear_fallback_and_monotonic():
    out = subtitles.map_word_times("egy kettő három négy", [], 2.0)
    starts = [a for a, _, _ in out]
    assert starts == sorted(starts) and starts[0] == 0.0 and out[-1][1] <= 2.0


def test_map_word_times_different_word_count():
    asr = [(0.0, 0.4, "egy"), (0.5, 1.6, "kettőhárom")]
    out = subtitles.map_word_times("egy kettő három", asr, 2.0)
    assert len(out) == 3 and out[-1][1] <= 1.6 + 1e-6


def test_chunk_words_respects_width_and_sentence_end():
    ws = [(i * 0.3, i * 0.3 + 0.25, w) for i, w in enumerate("Ez egy mondat. Ez pedig egy másik hosszabb".split())]
    lines = subtitles.chunk_words(ws, max_chars=15)
    assert lines[0][-1][2] == "mondat."
    assert all(len(" ".join(w for *_, w in l)) <= 15 for l in lines)


def test_build_ass_yellow_and_word_reveal():
    ass = subtitles.build_ass([(1.0, 1.4, "Szia"), (1.5, 2.0, "világ!")], 1280, 720)
    assert "&H0000FFFF" in ass                       # sárga
    assert "Dialogue: 0,0:00:01.00,0:00:02.35" in ass
    assert "\\t(500,501,\\alpha&H00&)}világ!" in ass  # 0,5 mp-cel később jelenik meg


def test_layout_vertical_video_fits():
    L = subtitles.layout(360, 640)
    assert 12 <= L["max_chars"] <= 42 and L["fontsize"] > 0


def test_clean_text_for_tts():
    assert clean_text('- „Szia" – mondta…') == "Szia, mondta."
    assert clean_text("Mi újság") == "Mi újság."


def test_duck_envelope_lowers_background_under_voice():
    import numpy as np
    sr = 1000
    v = np.zeros(3000, dtype=np.float32)
    v[1000:2000] = 0.3
    env = duck_envelope(v, sr, -6.0)
    assert env[500] > 0.99 and env[1800] < 0.6 and env[2900] > env[2100]


def test_system_prompt_formats():
    assert "magyar" in SYSTEM_PROMPT.format(target="magyar")
