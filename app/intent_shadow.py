"""Local intent classifier in shadow mode (r101).

For every message that still goes to the remote intent model, the message is
also embedded with the local e5 model (about 0.2s, run alongside the remote
call) and compared with a small set of generic example phrasings per coarse
intent. The local guess is only logged next to the remote one
(``intent_shadow`` lines); it never changes routing. After enough real
traffic, the agreement per intent decides which intents may later be routed
locally (turned on only at >=95% agreement, per the agreed plan).

The examples are generic phrasings written for this purpose -- no user data.
Everything here fails quietly: a missing, slow or failing embedder only means
no shadow line for that message.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable

LOGGER = logging.getLogger(__name__)

Embed = Callable[[str], Awaitable[list[float]]]

SEED_EXAMPLES: dict[str, tuple[str, ...]] = {
    "search": (
        "證件編號是多少", "我的護照號碼", "wifi密碼是什麼", "上次存的停車位在哪",
        "找一下機車申請的檔案", "海的照片傳給我", "給我那篇文章的連結", "之前存的菜單照片",
        "時間表", "幫我找發票", "我記的電話號碼", "有沒有存過餐廳的地址",
    ),
    "save": (
        "幫我記一下明天要繳電話費", "記住：車位在B2-15", "存起來 這是新的密碼",
        "備忘 牙醫改到下週三", "這個先幫我記著", "記下來 會員編號12345",
        "筆記：報告要加上參考資料", "幫我存這段話", "把這個記錄下來",
        "記一下 老闆說週五交", "我的新地址是台北市信義路", "今天午餐花了一百二",
    ),
    "reminder": (
        "晚上六點提醒我吃飯", "明天早上九點提醒我開會", "十分鐘後提醒我關火",
        "提醒我下午三點打電話", "明天叫我起床", "八點提醒我拿白紙", "週五提醒我交報告",
        "等一下提醒我喝水", "把提醒改到九點", "提醒延後十分鐘", "取消喝水的提醒", "我有哪些提醒",
    ),
    "cancel": (
        "刪掉這張", "取消剛剛存的", "刪除那筆記錄", "不要這個了", "把剛才的照片刪了",
        "移除這個連結", "刪除證件那筆", "剛才那個不用存", "把重複的刪掉", "清掉這筆",
    ),
    "chat": (
        "嗨", "你好", "謝謝", "哈哈", "你是誰", "晚安", "你可以做什麼", "好喔",
        "辛苦了", "你好厲害", "在嗎", "早安",
    ),
}

# The remote model's intents, folded onto the same coarse labels.
REMOTE_TO_COARSE = {
    "search": "search",
    "answer_question": "chat",
    "save": "save",
    "create_reminder": "reminder",
    "update_reminder": "reminder",
    "cancel_reminder": "reminder",
    "list_reminders": "reminder",
    "cancel_item": "cancel",
    "chat": "chat",
    "clarify": "unclear",
    "unsupported": "unclear",
    "unknown": "unclear",
}

NEIGHBOURS = 5
# Pause between example embeddings, leaving the local model free for real
# requests while the examples are embedded after a restart.
SEED_PAUSE_SECONDS = 0.05
_seeds: list[tuple[str, list[float]]] | None = None
_seeding: asyncio.Task[None] | None = None


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0


async def _embed_seeds(embed: Embed) -> None:
    global _seeds
    vectors: list[tuple[str, list[float]]] = []
    for label, phrases in SEED_EXAMPLES.items():
        for phrase in phrases:
            vectors.append((label, await embed(phrase)))
            await asyncio.sleep(SEED_PAUSE_SECONDS)
    _seeds = vectors


def reset() -> None:
    """Forget the embedded examples (tests; a changed embedding model)."""

    global _seeds, _seeding
    _seeds = None
    _seeding = None


def _ensure_seeds(embed: Embed) -> bool:
    global _seeding
    if _seeds is not None:
        return True
    if _seeding is None or (_seeding.done() and _seeds is None):
        _seeding = asyncio.create_task(_embed_seeds(embed), name="intent-shadow-seeds")
        _seeding.add_done_callback(_log_seed_failure)
    return False


def _log_seed_failure(task: asyncio.Task[None]) -> None:
    if not task.cancelled() and task.exception() is not None:
        LOGGER.info("Intent shadow examples could not be embedded: %s", task.exception())


async def classify(embed: Embed, text: str) -> tuple[str, float, float] | None:
    """(label, share of neighbour weight, best similarity) or None if not ready."""

    if not _ensure_seeds(embed):
        return None
    assert _seeds is not None
    vector = await embed(text)
    scored = sorted(
        ((label, _cosine(vector, seed)) for label, seed in _seeds),
        key=lambda item: item[1],
        reverse=True,
    )[:NEIGHBOURS]
    weights: dict[str, float] = {}
    for label, similarity in scored:
        weights[label] = weights.get(label, 0.0) + max(similarity, 0.0)
    total = sum(weights.values())
    if not total:
        return None
    label = max(weights, key=lambda key: weights[key])
    return label, weights[label] / total, scored[0][1]
