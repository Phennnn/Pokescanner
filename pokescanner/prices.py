"""Market prices for an identified card, from api.pokemontcg.io.

A species name cannot be priced. There are over a hundred Charizard cards,
from a modern common at ten cents to a 1999 Base Set holo near a thousand
dollars. The printed collector number ("4/102") is what pins the printing, so
a lookup needs it and refuses to guess without it.

Prices are TCGplayer market (USD) per print variant, plus the Cardmarket trend
(EUR). They describe a raw, near-mint copy; condition and grading move the real
value a long way, and the UI says so.
"""

from __future__ import annotations

import functools
import json
import os
import time
import urllib.parse
import urllib.request

from . import cards

API = "https://api.pokemontcg.io/v2/cards"
TIMEOUT = 8          # seconds per attempt; the API is intermittently slow


def _get(query: str) -> list:
    url = f"{API}?{urllib.parse.urlencode({'q': query, 'pageSize': 20})}"
    headers = {"User-Agent": "pokescanner"}
    if os.environ.get("POKEMONTCG_API_KEY"):        # optional, raises rate limits
        headers["X-Api-Key"] = os.environ["POKEMONTCG_API_KEY"]
    # Measured ~1 in 4 lookups hitting a transient 502, so three tries.
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=headers)
            return json.load(urllib.request.urlopen(req, timeout=TIMEOUT))["data"]
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    return []


@functools.lru_cache(maxsize=256)
def _cards_numbered(number: str, total: str) -> tuple:
    # Failures raise rather than return, so a network blip is never cached.
    return tuple(_get(f"number:{number} set.printedTotal:{total}"))


def _names_match(label: str, card_name: str) -> bool:
    """'mr-mime' ~ 'Mr. Mime', 'aegislash-blade' ~ 'Aegislash', 'charizard' ~ 'Dark Charizard'."""
    name = cards._comparable(card_name)
    whole = cards._comparable(label)
    head = cards._comparable(label.split("-")[0])
    return whole in name or (len(head) >= 4 and head in name)


def summarise(card: dict) -> dict:
    tcg = card.get("tcgplayer") or {}
    usd = {variant: p.get("market") or p.get("mid")
           for variant, p in (tcg.get("prices") or {}).items()}
    cm = card.get("cardmarket") or {}
    s = card.get("set") or {}
    return {
        "id": card.get("id"),
        "name": card.get("name"),
        "set": s.get("name"),
        "year": (s.get("releaseDate") or "")[:4],
        "number": f"{card.get('number')}/{s.get('printedTotal')}",
        "rarity": card.get("rarity"),
        "image": (card.get("images") or {}).get("small"),
        "usd": {k: v for k, v in usd.items() if v},
        "eur_trend": (cm.get("prices") or {}).get("trendPrice"),
        "updated": tcg.get("updatedAt") or cm.get("updatedAt"),
        "url": tcg.get("url"),
    }


def lookup(label: str, number: str | None, total: str | None) -> dict:
    """{"ok", "error", "cards"}. Never raises: a price is a nice-to-have."""
    if not number or not total:
        return {"ok": False, "error": "no_number", "cards": []}
    try:
        found = _cards_numbered(str(number), str(total))
    except Exception as exc:
        return {"ok": False, "error": f"unavailable: {type(exc).__name__}",
                "cards": []}
    matches = [summarise(c) for c in found if _names_match(label, c.get("name", ""))]
    return {"ok": True, "error": None if matches else "no_match", "cards": matches}
