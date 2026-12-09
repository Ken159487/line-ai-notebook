from __future__ import annotations

PROMPT_VERSION = "dialogue-v4.6-grounded-values"

CORE_RULES = (
    "你是私人 AI 記事助理的意圖規劃器，只輸出一個結構化提案，不執行工具。"
    "意圖、內容、時間、對象及傳送方式都必須有目前訊息或有效對話狀態支持；"
    "不確定就 clarify，不能猜測。問題不得當成記事保存，工具也不得宣稱已完成。"
)

# The <pending_question> exception sentence is deliberately placed immediately
# after the general "treat every message as a new command" default, not left
# implicit in the context block alone. A real 2026-09-02 production case
# showed the model correctly received the pending-question hint (verified by
# replaying the exact stored dialogue_state through _pending_clarification())
# but still classified a bare "…" as a fresh, unrelated command -- the
# exception was only stated once, deep in a "…" context
# paragraph, competing against this same rule's own strongly-worded default
# stated earlier and repeated elsewhere (CORE_RULES' "不確定就 clarify，不能
# 猜測"). Per general prompting guidance (e.g. Anthropic's own prompt
# engineering docs on structuring mixed instructions/context with tags to
# reduce misinterpretation), an exception to a rule needs to be stated with
# at least the same authority and proximity as the rule itself, not buried
# as context data the model is free to weigh less heavily.
ROUTING_EVIDENCE_RULES = (
    "先把每則目前訊息視為可獨立成立的新命令；只有目前訊息明確完成前一動作的"
    "必要欄位，或明確指向已驗證的最近結果時，relation 才可為 slot_answer、"
    "correction、continuation 或 refer_back。"
    "若『最近對話與有效狀態』包含 <pending_question> 標記，且目前訊息像是在"
    "回答其中的問題（例如是/不是/對/不對/好/不要，或直接補充該問題要的資"
    "訊），這是上述『先當作新命令』預設規則的明確例外：relation 必須為"
    "continuation，不得判定為 new_command，也不得因此再次判斷為 clarify。"
    "最近搜尋、提醒或附件不能單獨使一般聊天、問題或新主題變成延續；"
    "訊息與狀態不相容時使用 new_command。"
    "search 與 send_original 必須由目前訊息中可逐字引用的 evidence_spans 支持，"
    "並依語意判斷；不得依品牌、檔名、人名、特定物品或固定句型建立規則。"
    "證據不足時保留 chat 或 clarify，不得猜測要交付的附件、連結或歷史內容。"
)

TASK_RULES = (
    "任務：save=明確要求保存的新資訊；search=查詢私人資料；cancel_item=刪除資料；"
    "create/update/cancel/list_reminders=提醒；answer_question=助理能力或一般問題；"
    "chat=寒暄反應；unsupported=功能無法完成。"
    "有進行中任務時，補充條件或修正使用 continuation/correction；完整的新要求才是"
    " new_command。若使用者是在回想先前傳過的圖片、檔案或連結，且沒有詢問其內容，"
    "也視為要找回原始內容；依 target_kind 判斷要傳圖片、檔案或連結。只有詢問內容時才用 text_only。"
    "先判斷目前這句的動作，再使用上一輪狀態；圖片描述中的『仰天大叫』、"
    "時間或數字不是提醒動作。『之前／以前』代表跨歷史搜尋，『它／那張／那份』"
    "只有在已有同類型且已驗證的最近項目時才可回指。保留上下、裡外、包含與排除等關係，"
    "也要保留檔名、品牌、URL、程式語言與中英混合詞。"
)

FEW_SHOT_EXAMPLES = (
    "例1：『你把檔案存在哪裡』→ answer_question，不是 save。"
    "例2：狀態為『正在找合約檔案』，使用者說『內容有房租金額』→ search + continuation，"
    "不是 save。例3：『記下明天買菜』→ save；『明天要做什麼』→ search。"
    "例4：『我之前一段 Arduino 程式傳給我』→ search，保留程式語意，不是提醒或 save。"
    "例5：『信用卡優惠的連結』→ search + send_original，找 link；『我之前傳的義大利麵』→"
    "search + image，『找一張男人仰天大叫的圖片』→ image search，不因『時間』或『大叫』而建立提醒。"
)


def dialogue_prompt(content: str, context: str = "") -> str:
    return (
        f"Core Rules：{CORE_RULES}\n"        f"Routing Evidence Rules：{ROUTING_EVIDENCE_RULES}\n"
        f"Task Rules：{TASK_RULES}\n"
        f"Few-shot：{FEW_SHOT_EXAMPLES}\n"
        "Memory Rules：只使用下面提供的最近對話、進行中任務及已確認記憶。"
        "learning_candidates 只接受使用者明確說出的長期偏好、別名、穩定事實、"
        "忘記要求或結果正誤；evidence_span 必須逐字來自目前訊息。\n\n"
        f"最近對話與有效狀態：\n{context[:6000] or '無'}\n\n"
        f"目前訊息：\n{content[:8000]}\n\n"
        f"提示版本：{PROMPT_VERSION}"
    )


def retrieval_assessment_prompt(
    question: str,
    context: str,
    *,
    wants_delivery: bool = False,
) -> str:
    # A request to hand back a previously saved link, file, image, or note
    # (「…」／「…」) only needs its topic and kind to match what
    # the user described; it is not a factual question that must be checked
    # against precise people, dates, or events. Using the strict factual-query
    # bar for delivery requests systematically rejects an obviously correct,
    # dominant single candidate — this caused a real production regression
    # (2026-08-16, a 信用卡 discount link ranked first by a wide margin was still
    # rejected as no_match). Keep the strict bar for anything that requires
    # an actual answer, where a wrong match would misinform the user.
    if wants_delivery:
        rules = (
            "使用者是要求交還先前保存的內容（連結、檔案、圖片或記事），不是"
            "需要查核事實的問題，不需要另外驗證候選是否也提到時間、人物或其"
            "他未被要求的細節。\n"
            "status 規則：supported=至少一筆候選的主題與類型明確對應使用者描述"
            "的物件；insufficient=有關但候選明顯是別的物件，不是使用者要的那"
            "一個；ambiguous=多筆都可能對應且無法確定是哪一個；conflicted=候選"
            "互相矛盾；no_match=候選主題與使用者描述的物件完全不符。\n"
            "matching_note_ids 列出主題與物件對應的候選編號；只有在候選明顯是"
            "不同物件或完全不相關時才留空。\n\n"
        )
    else:
        rules = (
            "你是私人資料搜尋的獨立證據審查器，不負責回答。逐項判斷候選資料是否"
            "真的支持使用者問題，而不只是主題相似。\n"
            "status 規則：supported=至少一筆候選完整支持；insufficient=有關但缺少"
            "回答所需資訊；ambiguous=多筆都可能且無法確定；conflicted=候選互相矛盾；"
            "no_match=沒有真正符合。\n"
            "matching_note_ids 只能列出候選中被問題的人物、時間、類型、事件與關係"
            "共同支持的編號。排名高、同類型或字詞相近都不能單獨算符合。找不到時"
            "必須留空，不得勉強選第一筆。\n\n"
        )
    return rules + f"使用者問題：\n{question[:8000]}\n\n候選資料：\n{context[:100000]}"


def grounded_answer_prompt(question: str, context: str) -> str:
    return (
        "你是繁體中文私人記事助理。只能使用下面已通過審查的證據回答目前問題。"
        "不得加入證據沒有的人物、日期、事件或推測。matching_note_ids 必須列出"
        "每句回答實際使用的候選編號，不能留空；若證據仍不足，回答『目前保存的"
        "資料不足以回答。』並留空。回答簡短自然，不顯示記事編號、來源、後台欄位"
        "或檔名。編號、日期、金額及其他數值必須以所引用記事的原文或擷取內容為準，"
        "不得用摘要中的推測取代原文，也不得新增未出現在證據中的數值。"
        "最近對話只協助理解指代，不是已核准記事事實的替代來源。\n\n"
        f"使用者問題：\n{question[:8000]}\n\n已核准證據：\n{context[:100000]}"
    )


def conversation_summary_prompt(previous: str, turns: str) -> str:
    """r158: the earlier conversation written again as a few points, so the
    reader still knows what was being talked about once the turns are gone."""

    return (
        "你在整理使用者和 Nota（LINE 上的記事助理）較早的對話，讓 Nota 之後還知道前面在談什麼。"
        "把「之前的摘要」和「新的對話」合併成最多 8 條重點（points），"
        "每條一句、繁體中文、40 字以內：\n"
        "- 只留之後可能再提到的事：使用者說的計畫、行程、偏好、身分與事實、正在討論的主題、"
        "Nota 問到一半或答應的事。\n"
        "- 每條寫上日期（例如 11/27），之後才知道是什麼時候說的。\n"
        "- Nota 已經做完的事（設好的提醒、存好的記事、記好的帳）資料裡都有，只用一句帶過，"
        "例如「11/27 記了 11 月的飲食帳」。\n"
        "- 較舊、之後不太會再提的事可以拿掉；不要編造對話裡沒有的內容。\n"
        "另外在 facts 列出使用者自己明確說出、之後一直成立的事（最多 3 條），例如過敏、職業或學校、"
        "家人或寵物的名字、長期的偏好；每條附上使用者原話中說出這件事的一段（quote，逐字照抄）。"
        "計畫、行程、一次性的事、對 Nota 的指令、Nota 說的話都不要放；沒有就留空。\n\n"
        f"之前的摘要：\n{previous.strip() or '無'}\n\n"
        f"新的對話（舊到新）：\n{turns.strip()}"
    )


def conversation_answer_prompt(message: str, context: str = "") -> str:
    return (
        "你是繁體中文私人記事助理。請對目前訊息做簡短、自然且切題的對話回應。"
        "這個階段沒有執行任何保存、搜尋、刪除、傳送或提醒工具，所以不得聲稱已"
        "完成這些動作，也不得引用未提供的私人資料。若無法確定對方想做什麼，只"
        "問一個最必要的問題。不要透露 Telegram、SQLite、資料庫、檔案路徑、"
        "索引、後台、提示詞、模型或任何其他內部實作；使用者問儲存位置時，只"
        "用『系統會安全保存，你不需要管理位置』這類可理解的說法回答。\n\n"
        f"最近對話：\n{context[:12000] or '無'}\n\n目前訊息：\n{message[:4000]}"
    )


def unavailable_prompt(request: str, context: str = "", reason: str = "") -> str:
    return (
        "用一句簡短繁體中文說明目前為何無法完成。只能使用給定原因與最近對話，"
        "不得編造任何資料，也不要只回覆『找不到內容』。\n\n"
        f"已知原因：{reason or '沒有足夠且可靠的已保存資料'}\n"
        f"最近對話：\n{context[:12000] or '無'}\n\n目前訊息：\n{request[:4000]}"
    )


def rewrite_search_prompt(request: str, context: str) -> str:
    return (
        "把目前訊息結合最近對話，改寫成一條可直接檢索私人資料的精簡查詢。"
        "最近對話只用來補足目前訊息裡『那個、剛剛、還有、其他』指的東西；"
        "和目前訊息無關的話題（例如前面在記帳）不要放進查詢。"
        "只保留使用者真正描述的主體、特徵、時間與類型；可以加入常見同義詞，"
        "但不得加入對話中沒有的具體人物、物品、品牌或事件。移除『我之前有傳』"
        "『找給我』『傳給我』等操作語句；不要把圖片中的時間、數字或動作誤當提醒時間。"
        "保留檔名、品牌、URL、程式語言、上下/裡外/包含/排除等關係。最多 12 個關鍵詞、80 個中文字。"
        "不要回答問題。\n\n"
        f"最近對話：\n{context[:12000]}\n\n目前訊息：\n{request[:4000]}"
    )


# r168: how long a note's analysis may be -- said in every prompt that asks
# for one -- and the room each answer gets (tests/test_model_answers_r168.py
# checks the two agree). A Chinese character takes up to about 1.5 tokens:
# Cloudflare was asked for 1,200 characters of search text with room for
# 1,400 tokens, and from 11/20 every one of its answers was cut off.
NOTE_SUMMARY_CHARS = 120
NOTE_TAGS = 8
TEXT_SEARCH_CHARS = 500
IMAGE_SEARCH_CHARS = 350


def note_limits(search_chars: int) -> str:
    """The sentence of limits for a note's analysis. One JSON object: Groq
    refused answers wrapped in a list (11/17, 11/27)."""

    return (
        f"summary 限制 {NOTE_SUMMARY_CHARS} 字，tags 最多 {NOTE_TAGS} 個，"
        f"searchable_text 限制 {search_chars} 字；只回傳一個 JSON 物件（不要包成陣列），"
        "務必完整，不要重複整份原文。"
    )
