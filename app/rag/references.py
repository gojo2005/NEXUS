"""Match explicit page numbers and figure labels within retrieved PDF evidence."""

import re


_PAGE = re.compile(r"\b(?:pages?|pp?\.)\s*#?\s*(\d{1,6})\b", re.I)
_FIGURE = re.compile(r"\bfig(?:ure)?s?\.?\s*#?\s*(\d+(?:\.\d+)?[a-z]?)\b", re.I)


def extract_requested_pages(query: str) -> list[int]:
    return list(dict.fromkeys(int(n) for n in _PAGE.findall(query) if int(n) > 0))


def figure_labels(text: str) -> set[str]:
    return set(_FIGURE.findall(text.casefold()))


def figure_match(item: dict, figures: set[str]) -> int:
    """Prefer caption lines over incidental cross-references."""
    if not figures:
        return 0
    text = item.get("text") or ""
    for line in text.splitlines():
        match = _FIGURE.match(line.lstrip())
        if match and match[1].casefold() in figures:
            return 2
    return int(bool(figures & figure_labels(text)))


def prioritize_references(items: list[dict], pages: list[int], figures: set[str]) -> list[dict]:
    """Promote the best match per requested page, preserving context in the other slots."""
    best = {}
    for index, item in enumerate(items):
        page = item.get("page")
        if pages and page not in pages:
            continue
        score = figure_match(item, figures)
        if not pages and not score:
            continue
        key = page if pages else "figure"
        if key not in best or score > best[key][0]:
            best[key] = (score, index)
    promoted = [index for _, index in best.values()]
    return [items[i] for i in promoted] + [item for i, item in enumerate(items) if i not in promoted]
