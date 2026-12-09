from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, Field, ValidationError

# r168: a model's answer that ran past one limit used to be refused whole --
# on 11/28 ten tags (the limit 8) and the note kept no summary; Groq too
# refuses an answer its JSON schema's limits do not allow. The limits are
# now in the descriptions the model reads and kept here: a list keeps its
# first items, a text its first characters, a score stays between 0 and 1.
# What the program checks against the user's own words is never cut (a
# piece of a quote is another quote): an item too long is left out.


def _first(limit: int) -> BeforeValidator:
    return BeforeValidator(lambda value: value[:limit] if isinstance(value, list) else value)


def _cut(limit: int) -> BeforeValidator:
    return BeforeValidator(lambda value: value[:limit] if isinstance(value, str) else value)


def _between_0_and_1(value: Any) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return min(max(float(value), 0.0), 1.0)
    return value


Score = Annotated[float, BeforeValidator(_between_0_and_1)]


class NoteAnalysis(BaseModel):
    summary: Annotated[str, _cut(240)] = Field(
        description="以繁體中文撰寫、最多 120 字的客觀摘要",
    )
    tags: Annotated[list[str], _first(8)] = Field(
        default_factory=list,
        description="最多 8 個繁體中文搜尋標籤，不要重複",
    )
    searchable_text: Annotated[str, _cut(60_000)] = Field(
        default="",
        description="整理人名、地點、日期、品項、金額等可搜尋資訊，不得捏造",
    )


class TextUnderstanding(NoteAnalysis):
    intent: Literal["save", "search", "cancel"] = Field(
        description="save=保存新內容，search=查詢既有記事，cancel=取消或刪除既有記事"
    )
    query: str = Field(
        default="",
        description="search 或 cancel 的目標查詢；save 時留空",
    )
    target_kind: Literal["note", "image", "file", "link", "unknown"] = "unknown"
    wants_delivery: bool = Field(
        default=False,
        description="使用者是否要求傳回原圖片、檔案或連結",
    )


class LearningCandidate(BaseModel):
    operation: Literal["remember", "forget", "reinforce", "reject"] = Field(
        description=(
            "remember=保存明確且可重用的偏好、別名或事實；forget=使用者要求忘記；"
            "reinforce/reject=使用者明確肯定或否定目前指涉的資料"
        )
    )
    kind: Literal["preference", "alias", "fact", "artifact_feedback"] = Field(
        description="要學習的記憶種類"
    )
    key: str = Field(
        default="",
        description="使用者實際使用、日後可能再次出現的稱呼或主題，300 字以內",
    )
    value: str = Field(
        default="",
        description="只根據目前原話整理的偏好或事實；不得補充未說過的內容，1000 字以內",
    )
    evidence_span: str = Field(
        default="",
        description="目前訊息中逐字支持這項學習的原文片段，1000 字以內",
    )
    target_reference: Literal["", "last_artifact", "last_reminder"] = Field(
        default="",
        description="這項學習是否指向目前對話中的既有資料",
    )
    confidence: Score = Field(default=0.0)


CANDIDATE_LIMITS = {"key": 300, "value": 1000, "evidence_span": 1000}


def _fitting_candidates(value: Any) -> Any:
    """Each learning candidate on its own: one that does not fit (a kind
    the program does not know, a quote past its limit) is left out, and at
    most eight are kept -- the rest of the answer stands."""

    if not isinstance(value, list):
        return value
    kept: list[LearningCandidate] = []
    for item in value:
        try:
            candidate = LearningCandidate.model_validate(item)
        except ValidationError:
            continue
        if all(len(getattr(candidate, name)) <= limit
               for name, limit in CANDIDATE_LIMITS.items()):
            kept.append(candidate)
    return kept[:8]


class AssistantCommand(BaseModel):
    intent: Literal[
        "save",
        "search",
        "cancel_item",
        "create_reminder",
        "update_reminder",
        "cancel_reminder",
        "list_reminders",
        "answer_question",
        "chat",
        "clarify",
        "unsupported",
        "unknown",
    ]
    content: str = Field(default="", description="提醒事項或要保存的原始內容")
    query: str = Field(
        default="",
        description="搜尋、取消或修改時要處理的目標；保存時留空",
    )
    time_text: str = Field(default="", description="使用者原話中的日期時間片段")
    date_text: str = Field(default="", description="日期部分，例如明天或8月3日")
    period_text: str = Field(default="", description="時段部分，例如上午、下午或晚上")
    clock_text: str = Field(default="", description="鐘點部分，例如1.30或13:30")
    wants_delivery: bool = Field(
        default=False,
        description="搜尋時是否要求傳回原圖片、檔案或連結",
    )
    target_kind: Literal[
        "reminder",
        "task",
        "note",
        "image",
        "file",
        "link",
        "unknown",
    ] = Field(default="unknown", description="指令要處理的資料類型")
    relation: Literal[
        "new_command",
        "slot_answer",
        "correction",
        "continuation",
        "refer_back",
        "reaction",
        "unknown",
    ] = Field(
        default="unknown",
        description="目前訊息與上一輪對話的關係",
    )
    output_mode: Literal["text_only", "send_original"] = Field(
        default="text_only",
        description="只回答文字，或明確傳回找到的原始媒體",
    )
    evidence_spans: Annotated[list[str], _first(12)] = Field(
        default_factory=list,
        description="目前使用者訊息中直接支持此判斷的原文片段，不得改寫，最多 12 段",
    )
    missing_slots: Annotated[list[str], _first(12)] = Field(
        default_factory=list,
        description="完成動作仍缺少的必要資料，最多 12 項",
    )
    target_reference: Annotated[str, _cut(500)] = Field(
        default="",
        description="目前訊息指向的上一輪對象；沒有明確指涉時留空",
    )
    target_person_name: Annotated[str, _cut(200)] = Field(
        default="",
        description="指令要提醒、通知或直接回覆的對象姓名；沒有時留空",
    )
    ambiguity_reason: Annotated[str, _cut(500)] = Field(
        default="",
        description="需要澄清時的具體歧義；沒有歧義時留空",
    )
    learning_candidates: Annotated[
        list[LearningCandidate], BeforeValidator(_fitting_candidates)
    ] = Field(
        default_factory=list,
        description=(
            "最多 8 項。"
            "只列出使用者目前這句明確表達、未來可重用的偏好、別名、穩定事實、"
            "忘記要求或對目前資料的肯定/否定；一般指令與模型推測不可列入"
        ),
    )
    confidence: Score = Field(default=0.0)


class SearchRequest(BaseModel):
    query: str = Field(description="移除操作語句後，可直接檢索的主題與特徵")
    target_kinds: Annotated[
        list[Literal["image", "file", "link", "note"]],
        BeforeValidator(lambda value: [kind for kind in value
                                       if kind in ("image", "file", "link", "note")][:4]
                        if isinstance(value, list) else value),
    ] = Field(default_factory=list)
    wants_delivery: bool = Field(
        default=False,
        description="使用者是否要求傳回圖片、檔案或連結",
    )
    required_phrases: Annotated[list[str], _first(12)] = Field(
        default_factory=list,
        description="原句中不能被搜尋改寫丟失的明確物品與特徵，最多 12 個",
    )


class ConfirmationUnderstanding(BaseModel):
    decision: Literal["confirm", "reject", "other"] = Field(
        description=(
            "confirm=同意執行取消或刪除，reject=不要取消或要求保留，"
            "other=與確認問題無關"
        )
    )


class SearchAnswer(BaseModel):
    answer: str = Field(
        description="給使用者的繁體中文回答，不得包含記事編號、來源編號或內部欄位名稱"
    )
    matching_note_ids: Annotated[list[int], _first(12)] = Field(
        default_factory=list,
        description="回答實際引用的內部記事編號，最多 12 個；只供程式驗證，不顯示給使用者",
    )


class RetrievalAssessment(BaseModel):
    status: Literal[
        "supported",
        "insufficient",
        "ambiguous",
        "conflicted",
        "no_match",
    ]
    matching_note_ids: Annotated[list[int], _first(12)] = Field(
        default_factory=list, description="最多 12 個")
    reason: Annotated[str, _cut(500)] = Field(
        default="",
        description="簡短說明證據為何足夠、缺少或互相衝突",
    )


class SummaryFact(BaseModel):
    """r159: something about the user that stays true, with their own words.
    No length limits here: one long value must not lose the whole summary;
    the program cuts them (app/flows/earlier.py)."""

    fact: str = Field(default="", description="這件事，一句繁體中文，30 字以內")
    quote: str = Field(default="", description="使用者原話中說出這件事的一段，逐字照抄")


class ConversationSummary(BaseModel):
    """r158: what was said before the recent conversation, as points; r159
    and what about the user stays true (facts). The counts are the prompt's
    to ask and the program's to cut, not the schema's to refuse."""

    points: list[str] = Field(
        default_factory=list,
        description="最多 8 條重點，每條一句繁體中文、40 字以內，含日期",
    )
    facts: list[SummaryFact] = Field(
        default_factory=list,
        description="最多 3 條：使用者自己明確說出、之後一直成立的事；沒有就留空",
    )


class ConversationAnswer(BaseModel):
    answer: Annotated[str, _cut(1000)] = Field(
        description="簡短、自然的繁體中文回答，不得宣稱已執行任何工具動作",
    )
    matching_note_ids: Annotated[list[int], _first(12)] = Field(
        default_factory=list,
        description="真正符合問題的內部記事編號，最多 12 個；只供程式篩選，不顯示給使用者",
    )


class UnavailableAnswer(BaseModel):
    answer: str = Field(
        description="簡短說明目前為何沒有資料或無法完成，不得捏造已知資訊"
    )


class QueryRewrite(BaseModel):
    query: Annotated[str, _cut(500)] = Field(
        description="結合最近對話後，可直接用來搜尋私人記事的精簡查詢",
    )


class RerankItem(BaseModel):
    index: int = Field(ge=0)
    score: float


@dataclass(slots=True)
class StoredTelegramMessage:
    message_id: int
    file_id: str | None = None


@dataclass(slots=True)
class DownloadedContent:
    path: Any
    mime_type: str
    size: int


@dataclass(slots=True)
class SearchHit:
    note: dict[str, Any]
    score: float
    semantic_score: float
    lexical_score: float
    excerpt: str = ""
    rerank_score: float | None = None
    retrieval_sources: tuple[str, ...] = ()
    exact_score: float = 0.0
    fuzzy_score: float = 0.0
    matched_phrases: tuple[str, ...] = ()
    retrieval_score: float = 0.0
    freshness_bonus: float = 0.0
    importance_bonus: float = 0.0
    temporal_match_bonus: float = 0.0
    stale_penalty: float = 0.0
    conflict_penalty: float = 0.0
    superseded_penalty: float = 0.0
    final_score: float | None = None
