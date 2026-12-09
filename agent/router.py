"""Rule-based multi-model router (Article 6, Part 4 / Step 6).

Cheap, local, single-digit-millisecond routing: short questions with no tool
verb go to the small fast model; anything that reads, writes, or runs goes to
the larger model with the tool set attached. The decision is made, not faked --
but a production router would classify intent far more carefully than a verb
match (it weighs cost, model health, and availability too).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Tuple

_ARABIC_CLEAN_RE = re.compile(r"[\u064B-\u065F\u0670\u0640\u202A-\u202E\u2066-\u2069\u200E\u200F\u061C]")

# Verbs that imply the request needs the tool set (and therefore the big model).
# Includes edit/create verbs ("add a multiply method...") because an agentic
# request with no tools attached can't act -- the model just narrates. In a
# coding REPL a false "use tools" is cheap; a false "no tools" breaks the agent.
TOOL_VERBS = frozenset({
    "read", "write", "create", "edit", "run", "find", "list", "fix", "test",
    "search", "grep", "delete", "refactor", "implement", "open", "show",
    "add", "append", "insert", "remove", "rename", "update", "change",
    "modify", "replace", "make", "generate", "move", "document", "comment",
    # Arabic tool verbs (normalized without tashkeel/tatweel)
    "اقرا", "اقرأ", "اكتب", "عدل", "انشئ", "أنشئ", "شغل", "ابحث", "اعرض",
    "احذف", "اضف", "أضف", "اصلح", "أصلح", "اختبر", "طور", "حدث", "استبدل",
    "افتح", "وثق",
})

# Code-domain nouns that mark a request as being about *this repo's code* even
# with no tool verb or identifier ("the Calculator class", "a multiply method").
CODE_KEYWORDS = frozenset({
    "class", "method", "function", "def", "module", "import", "decorator",
    "variable", "parameter", "argument", "return", "exception", "attribute",
    # Arabic code nouns
    "دالة", "داله", "فئة", "ملف", "كود", "وحدة", "متغير", "معامل", "استثناء",
    "خطأ", "خطا", "مشروع", "مكتبة",
})

SMALL_MODEL_DEFAULT = "qwen2.5-coder:1.5b"

# Verbs that imply a WRITE (not just tool use). Measured motivation (Article 6
# Step 7): on the edit benchmark the 7B coder scored 3/5 while qwen3:32b went
# 3/3 -- edits are where the strongest available model earns its latency, and
# questions are where it doesn't. Routed to edit_model when one is configured.
WRITE_VERBS = frozenset({
    "write", "create", "edit", "fix", "add", "append", "insert", "remove",
    "rename", "update", "change", "modify", "replace", "refactor",
    "implement", "delete", "make", "generate", "move",
    # Arabic write verbs
    "اكتب", "عدل", "انشئ", "أنشئ", "احذف", "اضف", "أضف", "اصلح", "أصلح",
    "طور", "حدث", "استبدل",
})

_WORD = re.compile(r"[a-z\u0621-\u064A]+")


def _normalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFC", text or "")
    return _ARABIC_CLEAN_RE.sub("", norm).lower()


def _extract_words(text: str) -> set[str]:
    raw_words = set(_WORD.findall(text))
    expanded = set(raw_words)
    for w in raw_words:
        if w.startswith("ال") and len(w) > 3:
            expanded.add(w[2:])
        elif len(w) > 4 and w[0] in "وفبل" and w[1:3] == "ال":
            expanded.add(w[3:])
    return expanded

# Signals that a question is about *this repo's code* even without a tool verb,
# so it still needs the tools (and the big model). Cheap regex, ~microseconds.
_CODE_SIGNALS = (
    re.compile(r"\w+_\w+"),                 # snake_case identifier (process_payment)
    re.compile(r"[a-z]\w*[A-Z]\w*"),        # camelCase / PascalCase (CodingAgent)
    re.compile(r"\.[A-Za-z]{1,5}\b"),       # a file extension (config.py)
    re.compile(r"`[^`]+`"),                 # a `code` span in backticks
)


def looks_like_code_question(text: str) -> bool:
    norm = _normalize_text(text)
    words = _extract_words(norm)
    return bool(words & CODE_KEYWORDS) or any(p.search(text) for p in _CODE_SIGNALS)


def route(user_input: str, big_model: str,
          small_model: str = SMALL_MODEL_DEFAULT,
          edit_model: str = None) -> Tuple[str, bool]:
    """Pick a model and decide whether to attach tools.

    Returns ``(model_name, needs_tools)``. Three tiers when ``edit_model`` is
    set: write-implying requests go to the edit model, other repo/tool requests
    go to the big model, and short generic questions go to the small no-tools
    model. Whole-word matching on verbs keeps "address" from tripping "add".
    """
    text = _normalize_text(user_input or "")
    words = _extract_words(text)
    if edit_model and words & WRITE_VERBS:
        return edit_model, True          # edits: strongest available model
    needs_tools = bool(words & TOOL_VERBS) or looks_like_code_question(user_input or "")
    if not needs_tools and len(text) < 80:
        return small_model, False        # short, generic: small fast model
    return big_model, True               # chat / agent: larger model + tools
