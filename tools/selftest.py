"""Fast checks on the non-model parts of PokeScanner.

    python tools/selftest.py

No model weights and no pytest needed - this covers the type chart, the
form-aware name matching and the image preparation, which are the parts most
likely to break silently when the data files change.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pokescanner import cards, config, dex, prices, vision  # noqa: E402

CHECKS = []


def check(fn):
    CHECKS.append(fn)
    return fn


# -- type chart ---------------------------------------------------------------
@check
def type_chart_is_symmetric_in_size():
    assert len(dex.TYPES) == 18
    assert set(dex._CHART) == set(dex.TYPES)
    for attacker, row in dex._CHART.items():
        unknown = set(row) - set(dex.TYPES)
        assert not unknown, f"{attacker} hits unknown types {unknown}"


@check
def known_matchups_are_right():
    cases = [
        ("electric", ["ground"], 0.0),          # immunity
        ("water", ["fire", "ground"], 4.0),     # double weakness
        ("fighting", ["ghost"], 0.0),
        ("rock", ["fire", "flying"], 4.0),      # Charizard's famous 4x
        ("ground", ["flying", "steel"], 0.0),   # immunity beats weakness
        ("normal", ["rock", "steel"], 0.25),
        ("dragon", ["fairy"], 0.0),
        ("psychic", ["dark"], 0.0),
        ("grass", ["water"], 2.0),
    ]
    for attacker, defenders, expected in cases:
        got = dex.effectiveness(attacker, defenders)
        assert got == expected, f"{attacker} vs {defenders}: {got} != {expected}"


@check
def charizard_is_four_times_weak_to_rock():
    weak = dex.weaknesses("charizard")
    assert weak.get("rock") == 4.0, weak
    assert "grass" not in weak                  # Fire resists Grass


@check
def team_report_counts_members_not_types():
    report = dex.team_report(["charizard", "moltres"])
    # both are Fire/Flying, so both are weak to Rock
    assert report["weaknesses"]["rock"] == 2, report["weaknesses"]
    assert report["size"] == 2
    assert isinstance(report["uncovered_types"], list)


@check
def empty_team_report_is_safe():
    report = dex.team_report([])
    assert report["size"] == 0
    assert report["type_counts"] == {}


# -- name matching ------------------------------------------------------------
@check
def normalise_handles_awkward_names():
    cases = {
        "Mr. Mime": "mr-mime",
        "Farfetch'd": "farfetchd",
        "Flabébé": "flabebe",
        "Nidoran♀": "nidoran-f",
        "Ho-Oh": "ho-oh",
        "Type: Null": "type-null",
    }
    for raw, expected in cases.items():
        got = dex.normalise(raw)
        assert got == expected, f"{raw!r} -> {got!r}, wanted {expected!r}"


@check
def form_variants_resolve_to_their_species():
    if not config.STATS_CSV.exists():
        return "skipped (no stats csv)"
    for label, expected_dex in [("giratina-altered", 487),
                                ("aegislash-blade", 681),
                                ("deoxys-normal", 386),
                                ("zygarde-50", 718),
                                ("meowstic-male", 678)]:
        entry = dex.get(label)
        assert entry["has_stats"], f"{label} still has no stats"
        assert entry["pokedex_number"] == expected_dex, \
            f"{label} -> #{entry['pokedex_number']}, wanted #{expected_dex}"


@check
def every_class_has_a_typing():
    if not config.TYPES_CSV.exists():
        return "skipped (no types csv)"
    db = dex.load()
    missing = [k for k, v in db.items() if not v["types"]]
    assert not missing, f"{len(missing)} classes have no type: {missing[:5]}"


@check
def unknown_label_does_not_crash():
    entry = dex.get("not-a-pokemon")
    assert entry["types"] == []
    assert entry["has_stats"] is False


# -- image preparation --------------------------------------------------------
@check
def letterbox_preserves_aspect_ratio():
    img = Image.new("RGB", (400, 100), (10, 20, 30))
    out = vision.letterbox(img, 260)
    assert out.size == (260, 260)
    arr = np.asarray(out)
    # the padding is the canvas colour, the middle band is the image
    assert tuple(arr[0, 0]) == config.CANVAS_COLOR
    assert tuple(arr[130, 130]) == (10, 20, 30)


@check
def alpha_is_flattened_onto_the_canvas():
    img = Image.new("RGBA", (50, 50), (0, 0, 0, 0))
    img.paste((255, 0, 0, 255), (20, 20, 30, 30))
    out = vision.flatten_alpha(img)
    assert out.mode == "RGB"
    assert tuple(np.asarray(out)[0, 0]) == config.CANVAS_COLOR


@check
def isolate_crops_to_the_alpha_bbox():
    img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    img.paste((0, 200, 0, 255), (90, 90, 110, 110))     # 20x20 subject
    out = vision.isolate_subject(img, fill=1.0)
    assert out.size == (20, 20), out.size
    assert tuple(np.asarray(out)[10, 10]) == (0, 200, 0)


@check
def isolate_finds_a_subject_without_alpha():
    arr = np.full((240, 320, 3), 200, np.uint8)         # flat background
    arr[90:150, 120:200] = (30, 60, 180)                # a block in the middle
    out = vision.isolate_subject(Image.fromarray(arr), fill=1.0)
    w, h = out.size
    # should land near the 80x60 block rather than the whole 320x240 frame
    assert 40 < w < 160 and 30 < h < 140, out.size


@check
def prepare_accepts_arrays_and_paths_and_rgba():
    for source in (np.zeros((120, 160, 3), np.uint8),
                   np.zeros((120, 160, 4), np.uint8),
                   Image.new("RGB", (160, 120), (5, 5, 5))):
        out = vision.prepare(source, 224)
        assert out.size == (224, 224) and out.mode == "RGB"


@check
def prepare_survives_a_degenerate_image():
    # a single flat colour has no subject at all; must not raise
    out = vision.prepare(Image.new("RGB", (64, 64), (128, 128, 128)), 224)
    assert out.size == (224, 224)


# -- card reading -------------------------------------------------------------
@check
def ocr_typos_resolve_to_the_right_species():
    """The whole point of matching against a fixed vocabulary."""
    for typo, expected in [("Charitard", "charizard"), ("Charlzard", "charizard"),
                           ("PIKACHU", "pikachu"), ("Bulbasour", "bulbasaur"),
                           ("Gengarr", "gengar"), ("Snorlaxx", "snorlax")]:
        label, score = cards.match_species(typo)
        assert label == expected, f"{typo!r} -> {label!r} ({score:.2f})"


@check
def unrelated_words_do_not_match_a_species():
    for word in ["Trainer", "Weakness", "Resistance", "Retreat", "Illustrator"]:
        label, _ = cards.match_species(word)
        assert label is None, f"{word!r} wrongly matched {label!r}"


@check
def evolution_line_is_ignored():
    """'Evolves from Charmeleon' must not beat the card's own name."""
    import numpy as np

    def box(x, y, w, h):
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)

    boxes = [
        cards.TextBox("Charizard", 0.99, box(20, 10, 260, 46)),   # the name
        cards.TextBox("Evolves from Charmeleon", 0.99, box(20, 62, 200, 14)),
    ]
    label, _score, _raw = cards._best_species(boxes, 120)
    assert label == "charizard", label


@check
def card_reading_degrades_without_an_ocr_engine():
    """No engine installed must return an empty reading, not raise."""
    original = cards.OCR._kind
    try:
        cards.OCR._kind = "none"
        cards.OCR._engine = None
        reading = cards.read_card(Image.new("RGB", (200, 280), "white"))
        assert reading.label is None and reading.score == 0.0
    finally:
        cards.OCR._kind = original
        cards.OCR._engine = None


@check
def card_quad_is_found_and_rectified():
    import numpy as np
    scene = np.full((600, 800, 3), 60, np.uint8)
    # a card-shaped bright rectangle, 63x88 proportions
    scene[120:120 + 352, 260:260 + 252] = 240
    corners = cards.find_card(scene)
    assert corners is not None, "card quad not found"
    flat = cards.rectify(scene, corners)
    assert flat.size == (cards.CARD_W, cards.CARD_H)


@check
def artwork_window_is_not_mistaken_for_the_card():
    """A near-square inner panel must be rejected by the ratio filter."""
    import numpy as np
    scene = np.full((600, 800, 3), 60, np.uint8)
    scene[200:200 + 260, 300:300 + 280] = 240      # ratio ~0.93, too square
    assert cards.find_card(scene) is None


# -- prices ------------------------------------------------------------------
@check
def collector_numbers_parse():
    cases = {"4/102": ("4", "102"), "025/198": ("25", "198"),
             "SV 123 / 198": ("123", "198"), "Wizards58/102": ("58", "102"),
             "HP 120": None, "TG05/TG30": None}
    for text, expected in cases.items():
        got = cards.parse_number(text)
        assert got == expected, f"{text!r} -> {got}, wanted {expected}"


@check
def card_names_match_their_labels():
    for label, name in [("charizard", "Charizard"), ("charizard", "Dark Charizard"),
                        ("mr-mime", "Mr. Mime"), ("aegislash-blade", "Aegislash"),
                        ("nidoran-f", "Nidoran ♀")]:
        assert prices._names_match(label, name), (label, name)
    assert not prices._names_match("charizard", "Charmeleon")


@check
def price_summary_keeps_every_variant():
    card = {"id": "base1-4", "name": "Charizard", "number": "4", "rarity": "Rare Holo",
            "set": {"name": "Base", "printedTotal": 102, "releaseDate": "1999/01/09"},
            "tcgplayer": {"updatedAt": "2026/10/15", "prices": {
                "holofoil": {"market": 954.65, "mid": 587.98},
                "1stEditionHolofoil": {"market": None, "mid": 12000.0},
                "reverseHolofoil": {"market": None, "mid": None}}},
            "cardmarket": {"prices": {"trendPrice": 4184.6}}}
    out = prices.summarise(card)
    assert out["number"] == "4/102" and out["year"] == "1999"
    # market when present, mid as fallback, variants with no price dropped
    assert out["usd"] == {"holofoil": 954.65, "1stEditionHolofoil": 12000.0}, out["usd"]
    assert out["eur_trend"] == 4184.6


@check
def no_number_means_no_price():
    """Without the collector number there is no honest price to give."""
    res = prices.lookup("charizard", None, None)
    assert res == {"ok": False, "error": "no_number", "cards": []}, res


# -- runner -------------------------------------------------------------------
def main() -> int:
    passed = failed = skipped = 0
    for fn in CHECKS:
        name = fn.__name__.replace("_", " ")
        try:
            note = fn()
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {name}\n      {exc}")
        except Exception:
            failed += 1
            print(f"ERROR {name}")
            traceback.print_exc()
        else:
            if isinstance(note, str) and note.startswith("skipped"):
                skipped += 1
                print(f"skip  {name}  ({note})")
            else:
                passed += 1
                print(f"ok    {name}")

    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
