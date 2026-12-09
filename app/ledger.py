"""記帳: bookkeeping said in one sentence, read locally (r136).

The plan is docs/ai/LEDGER_PLAN.md; the cards are the canvas 「…」.

A message is an entry when it says how much and what it was for:
「…」「…」「…」「…」
「…」. It needs one sign that it is money: a word of
bookkeeping (記帳, 花了, 付了), a money mark (元, 塊, $, NT$, +), or a thing
people spend on (午餐, 加油, 房租, 星巴克) -- so 「…」,
「…」 and 「…」 stay notes. A reminder (「…
」), a question (「…」) and a plan (「…」) are never
entries.

Amounts are whole New Taiwan dollars as said (cents are kept); the database
stores hundredths. Dates look back: 「…」 said on 10/15 is three days ago,
「…」 is the last Friday.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Literal

Kind = Literal["expense", "income"]

# The display id of an entry: 「…」.
ENTRY_PREFIX = "E"
MAX_AMOUNT = 9_999_999
MAX_ITEM = 40
# One message may hold a few entries (「…」).
MAX_ENTRIES = 5

EXPENSE_CATEGORIES = (
    "餐飲", "交通", "購物", "居住", "娛樂", "醫療保健", "學習", "人情", "訂閱", "保險", "其他",
)
INCOME_CATEGORIES = ("薪資", "獎金", "兼職接案", "投資", "退款", "紅包", "其他收入")
OTHER_EXPENSE = "其他"
OTHER_INCOME = "其他收入"

# (category, subcategory, words). The longest word found wins; on a tie the
# first listed. Words are lower case; the item is compared lower-cased.
_EXPENSE_WORDS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("餐飲", "早餐", ("早餐", "早午餐", "蛋餅", "飯糰", "三明治", "吐司", "豆漿", "燒餅",
                    "油條", "蘿蔔糕", "早點")),
    ("餐飲", "午餐", ("午餐", "中餐", "午飯", "中飯", "便當")),
    ("餐飲", "晚餐", ("晚餐", "晚飯", "宵夜", "消夜", "夜宵")),
    ("餐飲", "飲料", ("飲料", "咖啡", "拿鐵", "美式", "奶茶", "珍奶", "紅茶", "綠茶", "烏龍",
                    "手搖", "果汁", "星巴克", "starbucks", "50嵐", "五十嵐", "清心", "可不可",
                    "迷客夏", "路易莎", "cama", "85度c", "茶湯會", "春水堂", "麻古", "得正",
                    "鶴茶樓", "大苑子", "康青龍", "茶飲", "汽水", "可樂", "啤酒", "豆花")),
    ("餐飲", "點心", ("點心", "零食", "甜點", "蛋糕", "雞排", "鹹酥雞", "鹽酥雞", "滷味",
                    "麵包", "下午茶", "餅乾", "冰淇淋", "雞蛋糕", "車輪餅", "紅豆餅", "鬆餅",
                    "剉冰", "布丁", "爆米花")),
    ("餐飲", "", ("吃飯", "餐費", "伙食", "外食", "餐廳", "火鍋", "燒肉", "拉麵", "牛肉麵",
                "滷肉飯", "魯肉飯", "水餃", "鍋貼", "麥當勞", "肯德基", "摩斯", "漢堡王",
                "漢堡", "必勝客", "達美樂", "壽司", "爭鮮", "聚餐", "外送", "foodpanda",
                "ubereats", "uber eats", "小吃", "炸雞", "披薩", "牛排", "自助餐", "義大利麵",
                "炒飯", "牛丼", "定食", "麵線", "鍋燒", "臭豆腐", "鹹水雞", "吃到飽", "熱炒",
                "快炒", "簡餐", "咖哩", "丼飯", "飲茶", "烤肉", "買菜", "菜錢", "菜市場", "食材",
                "水果", "牛奶", "麵", "飯", "餐", "吃", "茶", "酒")),
    ("交通", "大眾運輸", ("捷運", "公車", "客運", "悠遊卡加值", "一卡通加值", "加值悠遊卡",
                      "加值", "youbike", "ubike", "微笑單車")),
    ("交通", "計程車", ("計程車", "小黃", "uber", "叫車", "台灣大車隊", "55688")),
    ("交通", "油錢", ("加油", "油錢", "汽油", "油費", "充電")),
    ("交通", "停車", ("停車", "停車費")),
    ("交通", "高鐵台鐵", ("高鐵", "台鐵", "火車", "自強號", "區間車")),
    ("交通", "", ("交通", "車資", "車票", "過路費", "etc", "洗車", "保養", "修車", "機車",
                "gogoro", "換電", "驗車", "牌照稅", "燃料稅", "罰單")),
    ("購物", "日用品", ("日用品", "衛生紙", "洗髮精", "沐浴乳", "牙膏", "洗衣精", "全聯",
                    "家樂福", "好市多", "costco", "大潤發", "屈臣氏", "康是美", "寶雅",
                    "生活用品", "雜貨", "大創", "小北百貨", "清潔用品", "垃圾袋")),
    ("購物", "衣物", ("衣服", "褲子", "鞋子", "球鞋", "外套", "襯衫", "裙子", "包包", "優衣庫",
                    "uniqlo", "zara", "內衣", "襪子", "帽子", "鞋")),
    ("購物", "3C", ("手機", "耳機", "充電器", "電腦", "筆電", "平板", "3c", "滑鼠", "鍵盤",
                  "螢幕", "相機", "燦坤", "全國電子", "傳輸線", "行動電源")),
    ("購物", "寵物", ("寵物", "飼料", "貓砂", "狗糧", "貓糧", "罐罐", "獸醫")),
    ("購物", "", ("購物", "網購", "蝦皮", "momo", "pchome", "淘寶", "無印良品", "ikea", "宜家",
                "買東西", "超商", "便利商店", "7-11", "711", "小七", "全家", "萊爾富", "ok超商",
                "文具", "家具", "家電", "化妝品", "保養品")),
    ("居住", "房租", ("房租", "租金", "押金")),
    ("居住", "水電瓦斯", ("水費", "電費", "瓦斯", "水電")),
    ("居住", "網路電話", ("網路費", "電話費", "手機費", "電信費", "中華電信", "台灣大哥大",
                      "遠傳", "網路")),
    ("居住", "管理費", ("管理費",)),
    ("居住", "", ("修繕", "房貸", "裝潢", "搬家")),
    ("娛樂", "電影", ("電影", "威秀", "影城", "國賓")),
    ("娛樂", "遊戲", ("遊戲", "課金", "steam", "switch", "點數卡", "抽卡")),
    ("娛樂", "旅遊", ("旅遊", "住宿", "飯店", "民宿", "機票", "門票", "旅行", "出國", "露營")),
    ("娛樂", "", ("娛樂", "ktv", "唱歌", "演唱會", "展覽", "桌遊", "保齡球", "按摩", "打球",
                "球場", "游泳", "泡湯", "溫泉", "遊樂園", "動物園", "博物館", "網咖", "漫畫")),
    ("醫療保健", "", ("看醫生", "看病", "掛號", "掛號費", "醫藥費", "藥局", "牙醫", "診所",
                    "醫院", "健檢", "保健食品", "維他命", "健身房", "健身", "眼鏡", "看牙", "眼科",
                    "中醫", "推拿", "復健", "口罩", "藥")),
    ("學習", "書", ("買書", "博客來", "誠品", "金石堂", "書", "雜誌")),
    ("學習", "課程", ("課程", "學費", "補習", "上課", "線上課", "教材", "考試報名", "報名費")),
    ("人情", "紅包", ("包紅包", "紅包", "白包", "禮金", "份子錢")),
    ("人情", "禮物", ("禮物", "送禮", "伴手禮", "生日禮物")),
    ("人情", "", ("請客", "請吃飯", "孝親", "給爸媽", "給媽媽", "給爸爸", "零用錢", "零用金")),
    ("訂閱", "", ("netflix", "spotify", "icloud", "youtube premium", "disney+", "chatgpt",
                "apple music", "kkbox", "訂閱", "月費", "會員費")),
    ("保險", "", ("保險", "保費", "勞保", "健保", "壽險", "車險")),
    ("其他", "美容美髮", ("剪頭髮", "剪髮", "理髮", "美髮", "洗頭", "染髮", "燙髮", "美甲",
                      "美容")),
    ("其他", "手續費", ("手續費", "轉帳費", "跨行")),
    ("其他", "稅", ("所得稅", "房屋稅", "地價稅", "繳稅")),
    ("其他", "捐款", ("捐款", "捐錢", "樂捐")),
    ("其他", "洗衣", ("洗衣", "乾洗")),
)
_INCOME_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("薪資", ("薪水", "薪資", "月薪", "時薪", "日薪", "工資", "發薪", "領薪")),
    ("獎金", ("獎金", "獎學金", "年終", "紅利", "分紅", "三節", "全勤")),
    ("兼職接案", ("接案", "稿費", "兼職", "打工", "外快", "家教", "鐘點費", "演講費")),
    ("投資", ("股利", "股息", "配息", "利息", "賣股票", "獲利")),
    ("退款", ("退款", "退費", "退稅", "退貨", "退錢")),
    ("紅包", ("收到紅包", "拿到紅包", "收紅包", "壓歲錢")),
    # r157: 「…」 was spending of 其他; given (「…
    # 」, _GIVE_RE) it is 人情.
    ("其他收入", ("收入", "進帳", "入帳", "中獎", "發票中獎", "賣掉", "賣了", "零用錢", "零用金")),
)
# Said when the money comes in: 「…」「…」 (r157: 「…」 whole,
# so the 有 is not left on the item).
_INCOME_VERB_RE = re.compile(
    r"有收到|有拿到|有領到|收到|拿到|領到|領了|賺了|賺到|賺|進帳|入帳"
)
# r157: money given to someone is spending, whatever it is called.
_GIVE_RE = re.compile(r"^(?:給|包給|拿給|轉給)")
# r157: the meal an item names, when its food word is the longer match
# (「…」 was 餐飲 with no subcategory).
_MEALS = (
    ("早餐", ("早午餐", "早餐", "早點")),
    ("午餐", ("午餐", "中餐", "午飯", "中飯")),
    ("晚餐", ("晚餐", "晚飯", "宵夜", "消夜", "夜宵")),
)
_MEAL_WORD_RE = re.compile(r"早午餐|早餐|早點|午餐|中餐|午飯|中飯|晚餐|晚飯|宵夜|消夜|夜宵")

# Shops and products whose names hold digits or numerals: masked before
# amounts are read, so 「…」 is 60, not 50.
_NAMES_WITH_NUMBERS = ("50嵐", "五十嵐", "85度c", "7-11", "7-eleven", "711", "3c", "55688",
                       "1111", "ok超商", "disney+", "100元商店")

# Merchants: also kept on the entry (for later, e.g. 「…」 always 日用品).
_MERCHANTS = (
    "麥當勞", "肯德基", "摩斯", "漢堡王", "必勝客", "達美樂", "星巴克", "路易莎", "cama",
    "85度c", "50嵐", "五十嵐", "清心", "可不可", "迷客夏", "全家", "7-11", "711", "小七",
    "萊爾富", "全聯", "家樂福", "好市多", "costco", "大潤發", "屈臣氏", "康是美", "寶雅",
    "大創", "宜家", "ikea", "uniqlo", "優衣庫", "蝦皮", "momo", "pchome", "誠品", "博客來",
    "威秀", "爭鮮", "燦坤", "全國電子", "無印良品", "foodpanda", "uber eats", "ubereats",
)
_CANONICAL_MERCHANT = {"711": "7-11", "小七": "7-11", "五十嵐": "50嵐", "優衣庫": "Uniqlo",
                       "uniqlo": "Uniqlo", "ikea": "IKEA", "宜家": "IKEA", "costco": "好市多",
                       "cama": "cama", "85度c": "85度C", "momo": "momo", "pchome": "PChome",
                       "ubereats": "Uber Eats", "uber eats": "Uber Eats"}

# How it was paid. 悠遊卡 and 一卡通 are a payment only when used to pay
# (「…」); 「…」 is the thing bought.
_ACCOUNTS: tuple[tuple[str, str], ...] = (
    ("信用卡", r"(?:用|刷)?信用卡(?:付|支付|刷)?|刷卡|(?<![a-z])刷了?(?=\s*$)"),
    ("現金", r"付現金?|現金(?:付|支付)?|(?<![a-z])cash(?![a-z])"),
    ("LINE Pay", r"(?:用)?line\s*pay"),
    ("Apple Pay", r"(?:用)?apple\s*pay"),
    ("街口支付", r"(?:用)?街口(?:支付)?"),
    ("全支付", r"(?:用)?全支付"),
    ("台灣Pay", r"(?:用)?台灣\s*pay"),
    ("悠遊卡", r"(?:用|刷)悠遊卡|悠遊卡(?:付|支付|扣款?)"),
    ("一卡通", r"(?:用|刷)一卡通|一卡通(?:付|支付|扣款?)"),
    ("轉帳", r"(?:用)?(?:轉帳|匯款)(?:付|支付)?"),
)

_FULLWIDTH = str.maketrans(
    "０１２３４５６７８９＄＋，．：／", "0123456789$+,.:/"
)
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_ARABIC = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_CN_NUMBER = r"[零〇一二兩三四五六七八九十百千萬]+"
# 「…」「…」「…」「…」「…」「…」.
_MIXED = (
    r"\d+(?:\.\d+)?\s*[萬千kK](?:\s*\d+(?:\s*千)?|[一二兩三四五六七八九](?:千)?)?"
)
_CURRENCY = r"NT\$|NTD|NT|\$|新台幣|台幣"
_UNIT = r"元整|元|塊錢|塊|圓|NTD|TWD"
_AMOUNT_RE = re.compile(
    rf"(?P<sign>\+\s*)?(?P<currency>(?:{_CURRENCY})\s*)?"
    rf"(?P<number>{_MIXED}|{_ARABIC}|{_CN_NUMBER})"
    rf"(?P<unit>\s*(?:{_UNIT}))?",
    re.IGNORECASE,
)
# A number followed by these counts something else: 「…」「…」「…」.
_COUNTED_RE = re.compile(
    r"\s*(?:個|份|杯|碗|張|件|次|人|位|天|晚|夜|小時|分鐘|分|秒|公斤|斤|克|公克|公升|升|"
    r"cc|ml|度|樓|號|點|時|歲|年|月|日|週|周|期|台|輛|支|瓶|包|盒|罐|片|條|雙|本|顆|粒|隻|"
    r"餐|堂|站|公里|km|折|%|趟|間|坪|吋|寸|gb|tb|mb|g(?![a-z])|分之|成|倍|周年|號碼|碼|"
    r"樣|道|串|塊地|張票|組|套|箱|袋|罐|捲|斤|兩(?=[^0-9])|檔|集|頁|題|關|級|輪|局|場|名|"
    r"桌|格|行|段|則|筆|項|種|首|部|門|間|戶|層|座|口|頓|下|遍|回)",
    re.IGNORECASE,
)
# What marks a message as something other than spending, unless it says
# 記帳: a code, a phone, an address, a measurement.
_NOT_MONEY_RE = re.compile(
    r"密碼|帳號|編號|代碼|代號|驗證碼|電話|手機號|分機|地址|門牌|統編|身分證|車牌|郵遞區號|"
    r"座位|航班|班機|訂位|序號|會員號|會員編號|學號|帳戶|房號|車號|型號|尺寸|身高|體重|血壓|"
    r"血糖|心跳|分數|成績|溫度|步數|里程|號碼|wi-?fi|pin|網址|版本|第\s*\d|樓之|巷|弄|"
    r"郵局|發票號碼|統一編號|條碼|訂單編號|取貨碼|追蹤碼|密語|房間",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(
    r"[?？]|嗎[。！!～~]*$|呢[。！!～~]*$|多少|幾塊|幾元|貴不貴|貴嗎|划算|值得|值不值|怎麼|"
    r"為什麼|如何|是不是|會不會|可不可以|能不能|要不要|有沒有|哪裡|哪個|哪家|什麼時候"
)
_FUTURE_RE = re.compile(
    r"明天|明早|明晚|後天|大後天|下週|下周|下禮拜|下星期|下個月|下月|明年|待會|等一下|等等|"
    r"之後要|要繳|要付|準備要|打算|預計|記得"
)
_REMINDER_RE = re.compile(r"提醒|叫我|通知我|鬧鐘|別讓我忘|不要讓我忘|到時候")
_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
# A sum to work out (「…」) is the calculator's, not an entry.
_ARITHMETIC_RE = re.compile(
    r"^\s*\d+(?:\.\d+)?(?:\s*[+\-*/×÷xX]\s*\d+(?:\.\d+)?)+\s*[=?？]?\s*$"
)

# Words of bookkeeping. 「…」 also lets a message through that would
# otherwise look like a note.
_TRIGGER_RE = re.compile(
    r"^(?:請|麻煩)?(?:幫我)?(?:記帳|記一筆帳?|記一下帳|記個帳|記錄一筆|記下這筆|這筆記一下|"
    r"記支出|記收入|支出|收入)\s*[:：]?\s*"
)
_SPEND_RE = re.compile(r"花了|花掉|花費|花|付了|付掉|付|刷了|繳了|繳|交了|用了|共|總共|一共|合計")

# Words around the amount that are not the item.
_ITEM_NOISE = (
    re.compile(r"(?:花了|花掉|花費|花|付了|付掉|付|刷了|用掉|用了|共計|共|總共|一共|合計|總計|"
               r"大概|大約|約|差不多|才|要價|價格|價錢|金額|是|為)\s*$"),
    re.compile(r"^\s*(?:多|左右|而已|喔|哦|唷|啦|囉|了|整)"),
)
_ITEM_LEAD_RE = re.compile(
    r"^(?:我|我們|剛剛|剛才|今天我|然後|還有|另外|今日|這次|這個月|本月|在)+"
)
# A verb before the item: 「…」 is 一雙鞋. Kept when it leaves one
# character (「…」, 「…」).
_ITEM_VERB_RE = re.compile(r"^(?:買了|買|吃了|喝了|繳了|繳|付了|交了|去)")
_ITEM_TAIL_RE = re.compile(r"(?:的錢|的費用|費用|的|了|喔|啦|囉|唷|呢|吧|～|~|。|！|!|，|,|、)+$")
_PRONOUN_ITEM_RE = re.compile(r"^(?:這個|那個|它|這|那|東西|這些|那些|這筆|那筆|一筆)?$")

# Days, said looking back.
_DAY_BACK_RE = re.compile(r"大前天|前天|前晚|昨天|昨日|昨晚|昨早|今天|今日|今早|今晚|剛剛|剛才")
_DAY_BACK = {"大前天": 3, "前天": 2, "前晚": 2, "昨天": 1, "昨日": 1, "昨晚": 1, "昨早": 1,
             "今天": 0, "今日": 0, "今早": 0, "今晚": 0, "剛剛": 0, "剛才": 0}
_SLASH_DAY_RE = re.compile(
    r"(?<![0-9/.:])(?:(?P<year>20\d{2})\s*[/.-]\s*)?(?P<month>1[0-2]|0?[1-9])\s*/\s*"
    r"(?P<day>3[01]|[12][0-9]|0?[1-9])(?:\s*[號日])?(?![0-9/])"
)
_MONTH_DAY_RE = re.compile(
    r"(?:(?P<year>20\d{2})\s*年\s*)?(?P<month>1[0-2]|0?[1-9]|十[一二]?|[一二三四五六七八九])\s*月\s*"
    r"(?P<day>3[01]|[12][0-9]|0?[1-9]|三十一?|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|"
    r"[一二三四五六七八九])\s*[號日]"
)
_LAST_MONTH_DAY_RE = re.compile(
    r"(?P<which>上個?月|這個?月|本月)\s*(?P<day>3[01]|[12][0-9]|0?[1-9]|三十一?|"
    r"二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])\s*[號日]"
)
_DAY_OF_MONTH_RE = re.compile(
    r"(?<![0-9月/上下這本個第一二三四五六七八九十道路街巷段棟館區])"
    r"(?P<day>3[01]|[12][0-9]|0?[1-9]|三十一?|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|"
    r"[一二三四五六七八九])\s*號(?![0-9碼樓線門出])"
)
_WEEKDAY_BACK_RE = re.compile(
    r"(?P<last>上上?個?|這個?|本)?(?:週|周|星期|禮拜)(?P<weekday>[一二三四五六日天])"
)
_PERIOD_WORD_RE = re.compile(r"凌晨|早上|上午|中午|下午|傍晚|晚上|半夜")
_TIME_RE = re.compile(r"(?<![0-9])(?:[01]?\d|2[0-3])\s*[:：]\s*[0-5]\d(?![0-9])")
# r157: a month said alone (「…」): the entry is for that month.
_MONTH_ONLY_RE = re.compile(
    r"(?<![0-9/])(?:(?P<year>20\d{2})\s*年\s*)?(?P<month>1[0-2]|0?[1-9]|十[一二]?|"
    r"[一二三四五六七八九])\s*月份?(?!\s*(?:[0-9一二三四五六七八九十]|[號日底初中]))"
)
# r157: a day that starts a part of a list, 「…」;
# not either end of a span (「…」).
_LIST_DAY_RE = re.compile(
    r"(?<![0-9/.:\-–—~～〜到至])(?P<month>1[0-2]|0?[1-9])\s*(?:/|月)\s*"
    r"(?P<day>3[01]|[12][0-9]|0?[1-9])\s*[日號]?(?![0-9/])"
    r"(?!\s*(?:[-–—~～〜]|到|至)\s*[0-9])"
)


@dataclass(frozen=True)
class Draft:
    """One entry read from a message, before it is stored."""

    kind: Kind
    amount: Decimal
    item: str
    category: str
    subcategory: str = ""
    merchant: str = ""
    account: str = ""
    occurred_on: date = field(default_factory=date.today)
    # The category came from what was said (a word, a shop, a rule learned
    # from the user), not the fallback 其他.
    known_category: bool = True

    @property
    def amount_minor(self) -> int:
        return int((self.amount * 100).to_integral_value())


@dataclass(frozen=True)
class Learned:
    """…"""

    keyword: str
    kind: Kind
    category: str
    subcategory: str = ""


# --- numbers ------------------------------------------------------------------


def _cn_value(text: str) -> int | None:
    """「…」 120, 「…」 250, 「…」 1005, 「…」 35000,
    「…」 15, 「…」 800. None when it is not a number."""

    if not text or any(ch not in _CN_DIGITS and ch not in _CN_UNITS and ch != "萬" for ch in text):
        return None
    if "萬" in text:
        high, _, low = text.partition("萬")
        high_value = _cn_value(high) if high else 1
        if high_value is None:
            return None
        low_value = 0
        if low:
            # 「…」 is 35000: a lone digit after 萬 is thousands.
            if len(low) == 1 and low in _CN_DIGITS:
                low_value = _CN_DIGITS[low] * 1000
            else:
                low_value = _cn_value(low) or 0
        return high_value * 10000 + low_value
    total = 0
    digit: int | None = None
    last_unit = 10_000
    for ch in text:
        if ch in _CN_DIGITS:
            digit = _CN_DIGITS[ch]
            continue
        unit = _CN_UNITS[ch]
        total += (1 if digit is None else digit) * unit
        digit = None
        last_unit = unit
    if digit is not None:
        # 「…」: a digit after a unit is the next unit down.
        after_unit = len(text) >= 2 and text[-2] in _CN_UNITS
        total += digit * (last_unit // 10 if last_unit >= 100 and after_unit else 1)
    return total


def _mixed_value(text: str) -> Decimal | None:
    """「…」 1200, 「…」 25000, 「…」 12000, 「…」 12000,
    「…」 12000, 「…」 30000."""

    match = re.fullmatch(
        r"(?P<head>\d+(?:\.\d+)?)\s*(?P<unit>[萬千kK])\s*(?P<tail>\d+|[一二兩三四五六七八九])?"
        r"\s*(?P<tail_unit>千)?",
        text,
    )
    if match is None:
        return None
    unit = {"萬": 10000, "千": 1000, "k": 1000, "K": 1000}[match.group("unit")]
    value = Decimal(match.group("head")) * unit
    tail = match.group("tail")
    if tail:
        tail_value = int(tail) if tail.isdigit() else _CN_DIGITS[tail]
        if match.group("tail_unit"):
            value += tail_value * 1000
        elif len(str(tail_value)) == 1 or not tail.isdigit():
            # 「…」 is 1200, 「…」 is 25000: one digit is the next unit down.
            value += tail_value * unit // 10
        else:
            value += tail_value
    return value


@dataclass(frozen=True)
class _Amount:
    start: int
    end: int
    value: Decimal
    marked: bool  # $, 元, 塊, NT$ or a sign
    sign: bool


def _amounts(text: str) -> list[_Amount]:
    found: list[_Amount] = []
    for match in _AMOUNT_RE.finditer(text):
        number = match.group("number").strip()
        start, end = match.span()
        before = text[start - 1] if start else ""
        after = text[end:]
        currency = bool(match.group("currency"))
        unit = bool(match.group("unit"))
        sign = bool(match.group("sign"))
        is_cn = bool(re.fullmatch(_CN_NUMBER, number))
        # Part of a word, an id, a date, a time or a code -- but 「…」
        # is the name of something paid for, then its price.
        if before and re.match(r"[A-Za-z0-9#/:._\-]", before) and not currency and not sign:
            word = re.search(r"[A-Za-z]+$", text[:start])
            if not (word and _is_item_word(word.group(0))):
                continue
        if re.match(r"[0-9/:.%]|[A-Za-z]", after[:1]) and not unit:
            continue
        # 「…」「…」 count something; 「…」「…」 do not.
        if not unit and _COUNTED_RE.match(after) and not _starts_with_item(after):
            continue
        if is_cn:
            # 「…」「…」「…」「…」 are not amounts.
            if before and (before in "第週周期拜星" or before in _CN_DIGITS):
                continue
            if not (unit or currency) and (
                len(number) < 2 or not any(ch in number for ch in "十百千萬")
            ):
                continue
            if not (unit or currency) and re.match(r"[多幾來]?[個份杯碗張件次人位]", after):
                continue
            value: Decimal | None = Decimal(_cn_value(number) or 0) or None
        elif re.search(r"[萬千kK]", number):
            value = _mixed_value(number)
        else:
            digits = number.replace(",", "")
            # A phone, an account or a long code.
            if not (currency or unit) and (
                (digits.startswith("0") and len(digits) >= 4 and "." not in digits)
                or len(digits.split(".")[0]) >= 8
            ):
                continue
            try:
                value = Decimal(digits)
            except InvalidOperation:
                continue
        if value is None or value <= 0 or value > MAX_AMOUNT:
            continue
        found.append(_Amount(start, end, value, currency or unit or sign, sign))
    return found


# --- dates ----------------------------------------------------------------------


def _number_word(text: str) -> int:
    if text.isdigit():
        return int(text)
    return _cn_value(text) or 0


def _month_before(day: date, months: int = 1) -> tuple[int, int]:
    total = day.year * 12 + day.month - 1 - months
    return total // 12, total % 12 + 1


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _looking_back(year: int | None, month: int, day: int, today: date) -> date | None:
    """A month and day said without a year: this year's, or last year's when
    this year's has not come yet."""

    if year:
        return _safe_date(year, month, day)
    target = _safe_date(today.year, month, day)
    if target is not None and target > today:
        target = _safe_date(today.year - 1, month, day)
    return target


def find_day(text: str, today: date) -> tuple[date | None, tuple[int, int] | None]:
    """The day an entry names, looking back, and where it was said."""

    for pattern in (_SLASH_DAY_RE, _MONTH_DAY_RE):
        match = pattern.search(text)
        if match:
            year = int(match.group("year")) if match.group("year") else None
            target = _looking_back(
                year, _number_word(match.group("month")), _number_word(match.group("day")), today
            )
            return target, match.span()
    match = _LAST_MONTH_DAY_RE.search(text)
    if match:
        months = 1 if match.group("which").startswith("上") else 0
        year, month = _month_before(today, months)
        return _safe_date(year, month, _number_word(match.group("day"))), match.span()
    match = _DAY_BACK_RE.search(text)
    if match:
        return today - timedelta(days=_DAY_BACK[match.group(0)]), match.span()
    match = _WEEKDAY_BACK_RE.search(text)
    if match:
        weekday = "一二三四五六日".index(match.group("weekday").replace("天", "日"))
        last = match.group("last") or ""
        if "上" in last:
            monday = today - timedelta(days=today.weekday())
            back = monday - timedelta(weeks=last.count("上"))
            return back + timedelta(days=weekday), match.span()
        if last and ("這" in last or "本" in last):
            monday = today - timedelta(days=today.weekday())
            return monday + timedelta(days=weekday), match.span()
        return today - timedelta(days=(today.weekday() - weekday) % 7), match.span()
    match = _DAY_OF_MONTH_RE.search(text)
    if match:
        day = _number_word(match.group("day"))
        target = _safe_date(today.year, today.month, day)
        if target is None or target > today:
            year, month = _month_before(today)
            target = _safe_date(year, month, day)
        return target, match.span()
    return None, None


# --- words ------------------------------------------------------------------------


def _mask(text: str) -> str:
    """Names that hold numbers, blanked out (same length) so their digits
    are not read as amounts."""

    lowered = text.lower()
    masked = list(text)
    for name in _NAMES_WITH_NUMBERS:
        start = lowered.find(name)
        while start != -1:
            for index in range(start, start + len(name)):
                masked[index] = "＿"
            start = lowered.find(name, start + len(name))
    return "".join(masked)


def _is_item_word(word: str) -> bool:
    lowered = word.lower()
    return any(lowered == name for _, _, names in _EXPENSE_WORDS for name in names) or (
        lowered in _MERCHANTS
    )


def _starts_with_item(text: str) -> bool:
    """「…」「…」: what follows an amount is a thing paid for."""

    lowered = text.lstrip().lower()
    return any(
        len(word) >= 2 and lowered.startswith(word)
        for _, _, words in _EXPENSE_WORDS
        for word in words
    ) or any(lowered.startswith(word) for _, words in _INCOME_WORDS for word in words)


def _expense_category(item: str) -> tuple[str, str, str] | None:
    """(category, subcategory, word) for the longest word in the item."""

    lowered = item.lower()
    best: tuple[int, str, str, str] | None = None
    for category, subcategory, words in _EXPENSE_WORDS:
        for word in words:
            if word in lowered and (best is None or len(word) > best[0]):
                best = (len(word), category, subcategory, word)
    return (best[1], best[2], best[3]) if best else None


def _income_category(item: str) -> tuple[str, str] | None:
    lowered = item.lower()
    best: tuple[int, str, str] | None = None
    for category, words in _INCOME_WORDS:
        for word in words:
            if word in lowered and (best is None or len(word) > best[0]):
                best = (len(word), category, word)
    return (best[1], best[2]) if best else None


def meal_of(item: str) -> str:
    """…"""

    for meal, words in _MEALS:
        if any(word in item for word in words):
            return meal
    return ""


def merchant_of(item: str) -> str:
    lowered = item.lower()
    found = [name for name in _MERCHANTS if name in lowered]
    if not found:
        return ""
    name = max(found, key=len)
    return _CANONICAL_MERCHANT.get(name, name)


def _learned_match(item: str, learned: list[Learned]) -> Learned | None:
    lowered = item.lower()
    hits = [rule for rule in learned if rule.keyword and rule.keyword.lower() in lowered]
    return max(hits, key=lambda rule: len(rule.keyword)) if hits else None


def _account(text: str) -> tuple[str, tuple[int, int] | None]:
    lowered = text.lower()
    for name, pattern in _ACCOUNTS:
        match = re.search(pattern, lowered)
        if match and match.group(0).strip():
            return name, match.span()
    return "", None


def _clean_item(text: str) -> str:
    item = re.sub(r"\s+", " ", text).strip(" ，,、。:：;；~～-")
    for _ in range(3):
        before = item
        item = _ITEM_LEAD_RE.sub("", item).strip()
        item = _ITEM_TAIL_RE.sub("", item).strip()
        item = re.sub(r"^(?:的|在|於)\s*", "", item)
        if item == before:
            break
    verb = _ITEM_VERB_RE.match(item)
    if verb and len(item) - verb.end() >= 2:
        item = item[verb.end():].strip()
    # r157: 「…」 is 午餐 蛋炒飯.
    item = re.sub(rf"^({_MEAL_WORD_RE.pattern})\s*(?:吃了|喝了|吃|喝)(?=\S)", r"\1 ", item)
    item = re.sub(r"\s+", " ", item)
    return item[:MAX_ITEM]


def _cut(text: str, span: tuple[int, int] | None) -> str:
    if span is None:
        return text
    start, end = span
    return text[:start] + " " * (end - start) + text[end:]


def _strip_noise(before: str, after: str) -> tuple[str, str]:
    before = _ITEM_NOISE[0].sub("", before)
    after = _ITEM_NOISE[1].sub("", after)
    return before, after


# --- reading an entry -----------------------------------------------------------


def _normalize(text: str) -> str:
    return text.translate(_FULLWIDTH).replace("　", " ").strip()


def _classify(
    item: str, kind_hint: Kind | None, learned: list[Learned]
) -> tuple[Kind, str, str, bool, bool]:
    """(kind, category, subcategory, known, evidence) for an item.
    `evidence` says the item itself is something people pay for or earn."""

    rule = _learned_match(item, learned)
    if rule is not None and (kind_hint is None or rule.kind == kind_hint):
        return rule.kind, rule.category, rule.subcategory, True, True
    if kind_hint is None and _GIVE_RE.match(item):
        kind_hint = "expense"
    income = _income_category(item)
    expense = _expense_category(item)
    if kind_hint == "income" or (kind_hint is None and income and not (
        expense and len(expense[2]) > len(income[1])
    )):
        if income:
            return "income", income[0], "", True, True
        if kind_hint == "income":
            return "income", OTHER_INCOME, "", False, False
    if expense:
        word = expense[2]
        # A one-character word (飯, 書, 藥) only says enough on its own in a
        # short item: 「…」, not 「…」.
        evidence = len(word) >= 2 or len(item) <= 3
        subcategory = expense[1]
        meal = meal_of(item) if expense[0] == "餐飲" else ""
        if meal and subcategory in {"", "早餐", "午餐", "晚餐"}:
            # 「…」 is lunch, though 三明治 is a breakfast word.
            subcategory = meal
        return "expense", expense[0], subcategory, True, evidence
    return "expense", OTHER_EXPENSE, "", False, False


def _one(
    segment: str,
    amount: _Amount,
    offset: int,
    *,
    explicit: bool,
    kind_hint: Kind | None,
    learned: list[Learned],
) -> tuple[Draft, bool] | None:
    """The entry in one segment, and whether it shows it is money."""

    start, end = amount.start - offset, amount.end - offset
    before, after = _strip_noise(segment[:start], segment[end:])
    item = _clean_item(f"{before} {after}")
    if _PRONOUN_ITEM_RE.fullmatch(item):
        item = ""
    spent = bool(_SPEND_RE.search(segment[:start][-4:]))
    hint = kind_hint
    if amount.sign:
        hint = "income"
    kind, category, subcategory, known, evidence = _classify(item, hint, learned)
    # 「…」「…」「…」: money coming in, said with a
    # verb. The verb is not the item (but 「…」 still reads as 紅包).
    earned = hint == "income" and bool(_INCOME_VERB_RE.search(segment))
    if earned:
        if kind == "income" and "紅包" in item:
            category, subcategory, known = "紅包", "", True
        item = _INCOME_VERB_RE.sub("", item).strip()
    if not item and not (explicit or spent or earned):
        return None
    money = explicit or amount.marked or spent or evidence or earned
    return (
        Draft(
            kind=kind,
            amount=amount.value,
            item=item,
            category=category,
            subcategory=subcategory,
            merchant=merchant_of(item),
            known_category=known,
        ),
        money,
    )


def _list_days(text: str) -> list[re.Match[str]]:
    return list(_LIST_DAY_RE.finditer(text))


def _month_said(body: str, today: date) -> tuple[date | None, tuple[int, int] | None]:
    """r157: the day for an entry that names only its month: today in this
    month, the first of an earlier one (a later one is last year's)."""

    match = _MONTH_ONLY_RE.search(body)
    if not match:
        return None, None
    month = _number_word(match.group("month"))
    if not 1 <= month <= 12:
        return None, None
    year = int(match.group("year")) if match.group("year") else today.year
    if not match.group("year") and month > today.month:
        year -= 1
    if (year, month) == (today.year, today.month):
        return today, match.span()
    day = _safe_date(year, month, 1)
    return (day if day is not None and day <= today else None), match.span()


_DAY_SPAN_RE = re.compile(
    r"(?<![0-9/])(?P<month>1[0-2]|0?[1-9])\s*(?:/|月)\s*(?P<day>3[01]|[12][0-9]|0?[1-9])"
    r"\s*[日號]?\s*(?:[-–—~～〜]|到|至)\s*(?:(?:1[0-2]|0?[1-9])\s*(?:/|月)\s*)?"
    r"(?:3[01]|[12][0-9]|0?[1-9])\s*[日號]?(?![0-9])"
)


def _span_said(body: str, today: date) -> tuple[date | None, tuple[int, int] | None]:
    """r157: an entry for a span of days (「…」) goes on its
    first day; the end of the span was left on the item."""

    match = _DAY_SPAN_RE.search(body)
    if not match:
        return None, None
    return (
        _looking_back(None, int(match.group("month")), int(match.group("day")), today),
        match.span(),
    )


def parse_entries(
    text: str, today: date, learned: list[Learned] | None = None
) -> list[Draft] | None:
    """The entries a message records, or None when it is not bookkeeping."""

    return _entries(text, today, learned or [])


def _entries(
    text: str,
    today: date,
    learned: list[Learned],
    *,
    explicit: bool = False,
    limit: int = MAX_ENTRIES,
) -> list[Draft] | None:
    raw = _normalize(text)
    if not raw or len(raw) > 120 or "\n" in raw.strip() and raw.count("\n") > MAX_ENTRIES:
        return None
    if _URL_RE.search(raw) or _ARITHMETIC_RE.fullmatch(raw):
        return None
    # r170: a budget is no spending -- 「…」 was recorded as a
    # NT$3,000 expense; 「…」 is spending.
    if mentions_budget(raw):
        return None
    # r157: more than one day is a list by day (parse_batch); read as one, every
    # entry went on the first day and 「…」 became part of an item.
    if len({(m.group("month"), m.group("day")) for m in _list_days(raw)}) > 1:
        return None
    trigger = _TRIGGER_RE.match(raw)
    explicit = explicit or trigger is not None
    body = raw[trigger.end():] if trigger else raw
    kind_hint: Kind | None = None
    if trigger and "收入" in trigger.group(0):
        kind_hint = "income"
    if _REMINDER_RE.search(body) or _QUESTION_RE.search(body) or _FUTURE_RE.search(body):
        return None
    if not explicit and _NOT_MONEY_RE.search(body):
        return None
    if _TIME_RE.search(body):
        body = _TIME_RE.sub(lambda m: " " * len(m.group(0)), body)
    day, day_span = _span_said(body, today)
    if day_span is None:
        day, day_span = find_day(body, today)
    if day_span is None:
        day, day_span = _month_said(body, today)
    if day_span is not None and day is None:
        return None
    occurred_on = day or today
    body = _cut(body, day_span)
    body = _PERIOD_WORD_RE.sub(lambda m: " " * len(m.group(0)), body)
    account, account_span = _account(body)
    body = _cut(body, account_span)
    if _INCOME_VERB_RE.search(body) and kind_hint is None:
        kind_hint = "income"
    masked = _mask(body)
    amounts = _amounts(masked)
    if not amounts or len(amounts) > limit:
        return None
    if len(amounts) == 1:
        read = _one(body, amounts[0], 0, explicit=explicit, kind_hint=kind_hint, learned=learned)
        if read is None or not read[1]:
            return None
        drafts = [read[0]]
    else:
        drafts = []
        start = 0
        for index, amount in enumerate(amounts):
            end = amounts[index + 1].start if index + 1 < len(amounts) else len(body)
            # Each part runs from the end of the last amount to the end of its own.
            cut_at = amount.end
            if index + 1 < len(amounts):
                gap = body[amount.end:end]
                tail = re.match(r"\s*(?:多|左右|元|塊)?", gap)
                cut_at = amount.end + (tail.end() if tail else 0)
            segment = body[start:cut_at] if index + 1 < len(amounts) else body[start:]
            read = _one(segment, amount, start, explicit=explicit, kind_hint=kind_hint,
                        learned=learned)
            if read is None or not read[0].item or not read[1]:
                return None
            drafts.append(read[0])
            start = cut_at
    return [replace(draft, occurred_on=occurred_on, account=account) for draft in drafts]


# --- a list by day (r157) ----------------------------------------------------------

# Entries one list may hold, and on one day of it.
MAX_BATCH = 100
MAX_DAY_ENTRIES = 8
# Asking for it to be recorded, anywhere in the list: 「…」.
_BATCH_ASK_RE = re.compile(
    r"(?:請|麻煩)?(?:幫我|幫忙)?(?:記成帳|記到帳本|記帳|記下來|記起來)(?:吧|喔|好嗎|一下)?"
)


@dataclass(frozen=True)
class Batch:
    """Entries over several days, 「…」. `asked`: the
    message asks for them to be recorded (else Nota asks first)."""

    drafts: tuple[Draft, ...]
    asked: bool

    @property
    def first(self) -> date:
        return min(draft.occurred_on for draft in self.drafts)

    @property
    def last(self) -> date:
        return max(draft.occurred_on for draft in self.drafts)

    @property
    def days(self) -> int:
        return len({draft.occurred_on for draft in self.drafts})


def parse_batch(
    text: str, today: date, learned: list[Learned] | None = None
) -> Batch | None:
    """r157: a list of entries by day, or None. Each part after a day is read
    as one message on that day; any part with money that does not read
    leaves the whole list alone, so nothing is half recorded. 11/27: a pasted
    month of meals (27 days, 54 entries) became a note, and 「…
」 five entries, the rest dropped."""

    raw = _normalize(text)
    if not raw or len(raw) > 4000 or _URL_RE.search(raw) or _REMINDER_RE.search(raw):
        return None
    days = _list_days(raw)
    if len({(m.group("month"), m.group("day")) for m in days}) < 2:
        return None
    asked = bool(_BATCH_ASK_RE.search(raw) or _TRIGGER_RE.match(raw))
    if _amounts(_mask(_BATCH_ASK_RE.sub(" ", raw[: days[0].start()]))):
        return None
    drafts: list[Draft] = []
    for index, mark in enumerate(days):
        end = days[index + 1].start() if index + 1 < len(days) else len(raw)
        part = _BATCH_ASK_RE.sub(" ", raw[mark.end(): end]).strip(" ：:，,、;；。.\n")
        if not part or not _amounts(_mask(part)):
            continue
        day = _looking_back(
            None, _number_word(mark.group("month")), _number_word(mark.group("day")), today
        )
        if day is None:
            return None
        read = _entries(part, day, learned or [], explicit=asked, limit=MAX_DAY_ENTRIES)
        if not read or any(not draft.item for draft in read):
            return None
        drafts.extend(replace(draft, occurred_on=day) for draft in read)
        if len(drafts) > MAX_BATCH:
            return None
    if len(drafts) < 2 or len({draft.occurred_on for draft in drafts}) < 2:
        return None
    return Batch(tuple(drafts), asked)


# --- commands -------------------------------------------------------------------

LEDGER_COMMAND_RE = re.compile(
    r"^(改分類|改金額|改日期|改成收入|改成支出|刪除|確定刪除|保留|復原|看這筆)\s*#\s*[Ee]\s*(\d{1,9})"
    r"(?:\s+(.{1,30}))?$"
)


def ledger_command(text: str) -> tuple[str, int, str] | None:
    """(verb, entry id, rest) for what the ledger cards' buttons send:
    「…」, 「…」, 「…」, 「…」."""

    match = LEDGER_COMMAND_RE.fullmatch(re.sub(r"\s+", " ", _normalize(text)))
    if match is None:
        return None
    return match.group(1), int(match.group(2)), (match.group(3) or "").strip()


def entry_label(entry_id: int) -> str:
    return f"#{ENTRY_PREFIX}{entry_id}"


# What the ledger cards' other buttons send: 「…」「…」
# 「…」「…」. In a group they come without an @ mention.
_BUTTON_RE = re.compile(
    r"^看(?:(?:20\d{2}年)?(?:1[0-2]|[1-9])月|今天|昨天|本週|上週|今年|去年|最近[1-9]\d?天|"
    r"(?:1[0-2]|[1-9])/(?:3[01]|[12]\d|[1-9])(?:–(?:1[0-2]|[1-9])/(?:3[01]|[12]\d|[1-9]))?)"
    r"(?:[一-鿿]{1,6})?(?:帳本|明細|的帳)?$"
)
# r157: what a list's cards send: 「…」「…」「…」
# 「…」「…」.
BATCH_COMMAND_RE = re.compile(
    r"^(?:(?P<verb>記下|刪除|確定刪除)這\s*(?P<count>\d{1,3})\s*筆帳"
    r"|(?P<other>不用記這些帳|保留這些帳))$"
)


def is_ledger_button(text: str) -> bool:
    said = re.sub(r"\s+", " ", _normalize(text))
    return (
        ledger_command(said) is not None
        or bool(_BUTTON_RE.fullmatch(said))
        or bool(BATCH_COMMAND_RE.fullmatch(said))
    )


def is_known_item(item: str) -> bool:
    """…"""

    return _expense_category(item) is not None or _income_category(item) is not None


def classify(item: str, kind: Kind) -> tuple[str, str]:
    """(category, subcategory) for an item said to be income or spending:
    「…」 changed to income is 紅包 收入."""

    if kind == "income" and "紅包" in item:
        return "紅包", ""
    _, category, subcategory, _, _ = _classify(item, kind, [])
    return category, subcategory


_CATEGORY_ALIASES = {
    "吃": "餐飲", "吃飯": "餐飲", "吃的": "餐飲", "餐費": "餐飲", "伙食": "餐飲", "食物": "餐飲",
    "飲食": "餐飲", "餐": "餐飲", "早餐": "餐飲", "午餐": "餐飲", "晚餐": "餐飲", "飲料": "餐飲",
    "點心": "餐飲", "宵夜": "餐飲", "交通費": "交通", "車錢": "交通", "油錢": "交通",
    "加油": "交通", "停車": "交通", "停車費": "交通", "捷運": "交通", "計程車": "交通",
    "日用品": "購物", "衣服": "購物", "衣物": "購物", "3c": "購物", "買東西": "購物",
    "房租": "居住", "水電": "居住", "水電費": "居住", "住": "居住", "家用": "居住",
    "電影": "娛樂", "遊戲": "娛樂", "旅遊": "娛樂", "玩": "娛樂", "看病": "醫療保健",
    "醫療": "醫療保健", "保健": "醫療保健", "醫藥": "醫療保健", "書": "學習", "課程": "學習",
    "教育": "學習", "紅包": "人情", "禮物": "人情", "社交": "人情", "訂閱費": "訂閱",
    "保費": "保險", "雜支": "其他", "其它": "其他", "薪水": "薪資", "工資": "薪資",
    "年終": "獎金", "接案": "兼職接案", "兼職": "兼職接案", "打工": "兼職接案",
    "股利": "投資", "利息": "投資", "退費": "退款",
}
# Subcategories said as the category: 「…」 is 餐飲 · 飲料.
_SUBCATEGORIES = {
    subcategory: category
    for category, subcategory, _ in _EXPENSE_WORDS
    if subcategory
}


def category_named(text: str) -> tuple[Kind, str, str] | None:
    """(kind, category, subcategory) for a category said in a few words:
    「…」「…」「…」「…」. None when it names none."""

    word = _normalize(text).lower()
    word = re.sub(
        r"^(?:這筆|這個|這|那筆|剛剛那筆|分類|類別|是|算|要|改成|改為|改|歸|分到|放到|放)+",
        "",
        word,
    )
    word = re.sub(r"(?:類|費用|才對|啦|喔|的錢)$", "", word).strip()
    if not word:
        return None
    if word in EXPENSE_CATEGORIES:
        return "expense", word, ""
    if word in INCOME_CATEGORIES:
        return "income", word, ""
    if word in _SUBCATEGORIES:
        return "expense", _SUBCATEGORIES[word], word
    alias = _CATEGORY_ALIASES.get(word) or _CATEGORY_ALIASES.get(word.removesuffix("費"))
    if alias:
        kind: Kind = "income" if alias in INCOME_CATEGORIES else "expense"
        sub = word if _SUBCATEGORIES.get(word) == alias else ""
        return kind, alias, sub
    if word.removesuffix("費") in EXPENSE_CATEGORIES:
        return "expense", word.removesuffix("費"), ""
    return None


def custom_category(text: str) -> str:
    """A category the user names that is not one of the defaults (「…」):
    kept as said, at most 8 characters."""

    word = re.sub(r"^(?:改分類|改成|改為|是|算)\s*", "", _normalize(text)).strip(" 。！!")
    return word[:8] if 1 <= len(word) <= 8 and not re.search(r"[0-9#?？]", word) else ""


# --- follow-ups to the entry just recorded ----------------------------------------

_JUST_FIX_RE = re.compile(
    r"^(?:不對|錯了|打錯了?|記錯了?|更正|修正|喔不|阿不|啊不|不是)?[，,\s]*"
    r"(?:剛剛那筆|剛剛的|剛剛|這筆|那筆)?\s*"
    r"(?:金額)?(?:是|應該是|改成|改為|改|其實是|要改成|更正為|更正成)\s*"
)
_JUST_DELETE_RE = re.compile(
    r"(?:把|將)?(?:剛剛|剛才)?(?:那筆|這筆|的)?(?:帳)?\s*(?:刪掉|刪除|刪了|不要了|不用記了?|別記了?|"
    r"不要記了?|取消掉?|撤銷|撤回|作廢)(?:吧|啦|好了|一下)?(?:剛剛|剛才)?(?:那筆|這筆|的)?(?:帳)?"
    r"[。！!]*"
    r"|(?:記錯了|打錯了|弄錯了)(?:[，,\s]*(?:刪掉|刪除|取消)(?:吧|啦)?)?[。！!]*"
)
_JUST_KIND_RE = re.compile(r"^(?:這是|是|改成|改為|算)?(收入|支出)(?:才對|啦|喔)?[。！!]*$")
_JUST_DAY_RE = re.compile(
    r"^(?:不對|錯了)?[，,\s]*(?:日期)?(?:是|改成|改為|改到|改|其實是)?\s*"
    r"(?P<day>.{1,10}?)(?:的|那天的?)?(?:才對|啦|喔)?[。！!]*$"
)


@dataclass(frozen=True)
class FollowUp:
    action: Literal["amount", "category", "kind", "day", "delete"]
    amount: Decimal | None = None
    kind: Kind | None = None
    category: str = ""
    subcategory: str = ""
    day: date | None = None


def follow_up(text: str, today: date) -> FollowUp | None:
    """What a short reply changes about the entry just recorded:
    「…」「…」「…」「…」「…」「…」
    「…」「…」「…」."""

    said = _normalize(text).strip()
    if not said or len(said) > 24 or _QUESTION_RE.search(said):
        return None
    if _JUST_DELETE_RE.fullmatch(said) or said in {"取消", "刪掉", "刪除", "不要了", "記錯了"}:
        return FollowUp("delete")
    kind_match = _JUST_KIND_RE.fullmatch(said)
    if kind_match:
        return FollowUp("kind", kind="income" if kind_match.group(1) == "收入" else "expense")
    lead = _JUST_FIX_RE.match(said)
    rest = said[lead.end():] if lead and lead.end() else said
    # An amount alone, or after 改成/是: 「…」「…」「…」.
    rest_amount = re.sub(r"(?:才對|啦|喔|吧|元才對|塊才對)[。！!]*$", "", rest).strip()
    amounts = _amounts(_mask(rest_amount))
    # 「…」「…」「…」: an amount alone, or confirmed.
    confirmed = rest_amount != rest
    if (lead and lead.end()) or rest_amount == said or confirmed:
        if len(amounts) == 1 and amounts[0].start == 0 and amounts[0].end == len(rest_amount):
            if (lead and lead.end()) or confirmed or amounts[0].marked or re.fullmatch(
                r"\d+", rest_amount
            ):
                return FollowUp("amount", amount=amounts[0].value)
    if lead and lead.end():
        named = category_named(rest)
        if named:
            return FollowUp("category", kind=named[0], category=named[1], subcategory=named[2])
    named = (
        category_named(said)
        if re.match(r"^(?:這筆|這個|這|那筆|剛剛那筆|分類|類別)?(?:是|算|要改成|改成|改為|歸|改)",
                    said)
        else None
    )
    if named:
        return FollowUp("category", kind=named[0], category=named[1], subcategory=named[2])
    day_match = _JUST_DAY_RE.fullmatch(said)
    if day_match and re.search(r"是|改|日期", said):
        day, span = find_day(day_match.group("day"), today)
        if day is not None and span is not None and span[1] - span[0] >= len(
            day_match.group("day").strip()
        ) - 1:
            return FollowUp("day", day=day)
    return None


# --- help ---------------------------------------------------------------------------

_HELP_RE = re.compile(
    # r145: 「…」「…」.
    r"^(?:我要|我想|想|要|開始|你?(?:可以|能|會))?(?:幫我)?(?:怎麼|如何)?(?:用)?記帳(?:嗎|功能|"
    r"說明|教學|怎麼用|要怎麼說|怎麼說|的方法|範例)?[?？。！!]*$"
    r"|^(?:記帳(?:要)?怎麼(?:用|記|說)|怎麼記一筆帳?|你(?:可以|能|會)記帳嗎)[?？。！!]*$"
)


def is_help_request(text: str) -> bool:
    return bool(_HELP_RE.fullmatch(re.sub(r"\s+", "", _normalize(text))))


# --- money words for formatting ----------------------------------------------------


def money(value: Decimal | int, *, sign: bool = False) -> str:
    """「…」, 「…」; with sign 「…」."""

    amount = Decimal(value)
    whole = amount == amount.to_integral_value()
    text = f"{int(amount):,}" if whole else f"{amount.normalize():,f}"
    return f"+{text}" if sign and amount > 0 else text


def from_minor(minor: int) -> Decimal:
    return (Decimal(int(minor)) / 100).normalize() if minor % 100 else Decimal(int(minor) // 100)


# --- asking about the ledger ----------------------------------------------------------

View = Literal["day", "period", "category", "list", "count", "most"]


@dataclass(frozen=True)
class Query:
    """A question about the ledger: 「…」「…」."""

    view: View
    start: date
    end: date  # the day after the last
    label: str  # 今天, 10/14（三）, 本週, 10 月
    category: str = ""
    subcategory: str = ""
    # A word to look for in the items (「…」), when it names no category.
    word: str = ""
    # A whole month (the cards compare it with the month before).
    month: bool = False
    # r157: how 「…」「…」 asked it (吃, 喝, 買, 去), for the answer.
    verb: str = ""


WEEKDAYS = "一二三四五六日"
_MONTH_NUMBER = r"1[0-2]|0?[1-9]|十[一二]?|[一二三四五六七八九]"
_RANGE_RE = re.compile(
    r"(?P<today>今天|今日)|(?P<yesterday>昨天|昨日)|(?P<before>前天)"
    r"|(?P<this_week>這週|這周|本週|本周|這禮拜|這個禮拜|這星期|這個星期|這一週)"
    r"|(?P<last_week>上週|上周|上禮拜|上個禮拜|上星期|上個星期)"
    r"|(?P<this_month>這個月|這月|本月|當月|這一個月)"
    r"|(?P<last_month>上個月|上月)"
    r"|(?P<this_year>今年)|(?P<last_year>去年)"
    r"|最近\s*(?P<days>[1-9][0-9]?|十|[一二兩三四五六七八九])\s*天"
    # r157: a span of days, as the period card's own button says it
    # (「…」); it was read as 11/1 alone, then not at all.
    r"|(?P<from_month>1[0-2]|0?[1-9])\s*(?:/|月)\s*(?P<from_day>3[01]|[12][0-9]|0?[1-9])"
    r"\s*[日號]?\s*(?:[-–—~～〜]|到|至)\s*(?:(?P<to_month>1[0-2]|0?[1-9])\s*(?:/|月)\s*)?"
    r"(?P<to_day>3[01]|[12][0-9]|0?[1-9])\s*[日號]?(?![0-9])"
    r"|(?:(?P<year>20\d{2})\s*年\s*)?(?P<month>" + _MONTH_NUMBER + r")\s*月份?"
    r"|(?P<md_month>1[0-2]|0?[1-9])\s*/\s*(?P<md_day>3[01]|[12][0-9]|0?[1-9])(?![0-9])"
)
_ASK_RE = re.compile(
    r"花了?多少|花了?幾|花掉多少|用了多少|花了?哪些|花了?什麼|買了?什麼|錢花(?:去|到)?哪|花在哪|"
    r"支出|花費|開銷|開支|消費|記了?(?:什麼|哪些|多少)|帳本|帳單|帳目|明細|收支|結餘|"
    r"收入(?:多少|有多少)?|賺了?多少|進帳多少|總共花|總花費|總支出|的帳|看帳|查帳|對帳|"
    r"記帳(?:紀錄|記錄|本)"
)
_ASK_ALONE_RE = re.compile(
    r"^(?:看|查|查看|打開|給我看|讓我看|我要看|我想看)?(?:一下)?(?:我的|全部的?)?"
    r"(?:帳本?|記帳紀錄|記帳記錄|收支|明細)(?:給我看|一下)?$"
)
_NOT_ASK_RE = re.compile(
    r"多少時間|多久|幾分鐘|幾小時|幾天|幾次|多少次|多少人|幾個人|提醒|行程|照片|相片|檔案|連結"
)
_ASK_LEAD_RE = re.compile(
    r"^(?:現在|那)?(?:請|麻煩)?(?:幫我)?(?:告訴我|跟我說|看一下|看看|查一下|查查|算一下|算算|"
    r"統計|整理|列出|給我看|我想看|我要看|看|查|顯示)?"
)
_ASK_FILLER_RE = re.compile(
    r"我|在|上面|上|的|了|錢|總共|一共|全部|所有|共|費用|費|呢|啊|啦|嗎|[?？]|給我看|一下|多少"
)
_LISTED_RE = re.compile(r"明細|花了?(?:哪些|什麼)|買了?什麼|記了?(?:什麼|哪些)")


def _month_start(year: int, month: int) -> date:
    return date(year, month, 1)


def next_month_start(day: date) -> date:
    return date(day.year + 1, 1, 1) if day.month == 12 else date(day.year, day.month + 1, 1)


def day_label(day: date, today: date) -> str:
    if day == today:
        return "今天"
    if day == today - timedelta(days=1):
        return "昨天"
    return f"{day.month}/{day.day}（{WEEKDAYS[day.weekday()]}）"


def month_query(year: int, month: int, today: date, view: View = "period") -> Query:
    start = _month_start(year, month)
    label = f"{month} 月" if year == today.year else f"{year} 年 {month} 月"
    return Query(view, start, next_month_start(start), label, month=True)


def _range(match: re.Match[str], today: date) -> tuple[date, date, str, bool]:
    """(start, end, label, whole month) for a period word."""

    groups = match.groupdict()
    if groups["today"] or groups["yesterday"] or groups["before"]:
        back = 0 if groups["today"] else 1 if groups["yesterday"] else 2
        day = today - timedelta(days=back)
        return day, day + timedelta(days=1), day_label(day, today), False
    monday = today - timedelta(days=today.weekday())
    if groups["this_week"]:
        return monday, today + timedelta(days=1), "本週", False
    if groups["last_week"]:
        return monday - timedelta(weeks=1), monday, "上週", False
    if groups["this_month"]:
        query = month_query(today.year, today.month, today)
        return query.start, query.end, query.label, True
    if groups["last_month"]:
        year, month = _month_before(today)
        query = month_query(year, month, today)
        return query.start, query.end, query.label, True
    if groups["this_year"]:
        return date(today.year, 1, 1), date(today.year + 1, 1, 1), f"{today.year} 年", False
    if groups["last_year"]:
        return date(today.year - 1, 1, 1), date(today.year, 1, 1), f"{today.year - 1} 年", False
    if groups["days"]:
        days = _number_word(groups["days"])
        return today - timedelta(days=days - 1), today + timedelta(days=1), f"最近 {days} 天", False
    if groups["from_month"]:
        first_month, first_day = int(groups["from_month"]), int(groups["from_day"])
        last_month = int(groups["to_month"] or first_month)
        last_day = int(groups["to_day"])
        # The span starts looking back; it may end ahead (「…」 on 11/27).
        first = _looking_back(None, first_month, first_day, today)
        if first is None:
            raise ValueError("no such day")
        year = first.year if (last_month, last_day) >= (first_month, first_day) else first.year + 1
        last = _safe_date(year, last_month, last_day)
        if last is None or last < first:
            raise ValueError("no such span")
        label = f"{first.month}/{first.day}–{last.month}/{last.day}"
        whole = first.day == 1 and last + timedelta(days=1) == next_month_start(first)
        if whole:
            label = month_query(first.year, first.month, today).label
        return first, last + timedelta(days=1), label, whole
    if groups["md_month"]:
        day = _looking_back(None, int(groups["md_month"]), int(groups["md_day"]), today)
        if day is None:
            raise ValueError("no such day")
        return day, day + timedelta(days=1), day_label(day, today), False
    month = _number_word(groups["month"])
    year = int(groups["year"]) if groups["year"] else today.year
    if not groups["year"] and month > today.month:
        year -= 1
    query = month_query(year, month, today)
    return query.start, query.end, query.label, True


def parse_query(text: str, today: date) -> Query | None:
    """A question about the ledger, or None.

    「…」 is the day's entries; 「…」「…」「…」
    the period's summary; 「…」「…」 one category;
    「…」「…」 the entries listed. Without a period it is
    this month: 「…」「…」."""

    said = re.sub(r"\s+", "", _normalize(text)).strip("。！!～~")
    if not said or len(said) > 30 or _URL_RE.search(said) or _NOT_ASK_RE.search(said):
        return None
    if _REMINDER_RE.search(said) or _FUTURE_RE.search(said):
        return None
    alone = _ASK_ALONE_RE.fullmatch(_ASK_LEAD_RE.sub("", said) or said)
    period = _RANGE_RE.search(said)
    asked = _ASK_RE.search(said)
    rest = said
    for found in (period, asked):
        if found is not None:
            rest = rest.replace(found.group(0), " ", 1)
    rest = _ASK_LEAD_RE.sub("", rest.strip())
    rest = re.sub(r"\s+", "", _ASK_FILLER_RE.sub(" ", rest))
    named = category_named(rest) if rest else None
    word = ""
    if rest and named is None and rest not in {"明細", "帳", "帳本"}:
        expense = _expense_category(rest)
        income = _income_category(rest)
        if (expense and expense[2] == rest.lower()) or (income and income[1] == rest):
            word = rest
        else:
            return None
    if not (asked or alone or (period and (named or word))):
        return None
    if _amounts(_mask(said.replace(period.group(0), "") if period else said)):
        return None
    try:
        if period is not None:
            start, end, label, whole = _range(period, today)
        else:
            this_month = month_query(today.year, today.month, today)
            start, end, label, whole = this_month.start, this_month.end, this_month.label, True
    except ValueError:
        return None
    listed = bool(_LISTED_RE.search(said))
    if named or word:
        category, subcategory = (named[1], named[2]) if named else ("", "")
        return Query("list" if listed else "category", start, end, label, category, subcategory,
                     word, whole)
    if listed:
        return Query("list", start, end, label, month=whole)
    if end - start == timedelta(days=1):
        return Query("day", start, end, label)
    return Query("period", start, end, label, month=whole)


# --- how often (r157) --------------------------------------------------------------

_TIMES_RE = re.compile(r"幾次|多少次|幾回")
_MOST_RE = re.compile(r"最多次|最常|次數最多|(?:吃|喝|買|去|點)最多")
_TALLY_VERBS = ("吃", "喝", "買", "去", "搭", "坐", "叫", "點", "加")
_TALLY_FILLER_RE = re.compile(
    r"我|們|了|的|總共|一共|共|嗎|呢|啊|啦|在|有|東西|什麼|甚麼|哪些|哪一種|哪種|哪一家|哪家|"
    r"哪一個|哪個|哪裡|是|最|次|過|到|錢|一下|看看|告訴|跟|說|請問|現在|那"
)
_NOT_TALLY_RE = re.compile(r"提醒|行程|照片|相片|檔案|連結|記事|運動|睡|醒|上課|開會")


def tally_name(item: str) -> str:
    """The item as 「…」 names it: without its meal or verb
    (「…」「…」 are both 蛋炒飯)."""

    name = _MEAL_WORD_RE.sub("", item).strip()
    name = re.sub(r"^(?:吃了|喝了|買了|吃|喝|買)", "", name)
    return re.sub(r"\s+", "", name)


def tally_key(item: str) -> str:
    """What 「…」 counts the item as (tally_name, lower case)."""

    return tally_name(item).lower()


def has_amount(text: str) -> bool:
    return bool(_amounts(_mask(_normalize(text))))


def amounts_said(text: str) -> set[Decimal]:
    """r170: every amount in the words -- what a model's amount is checked
    against."""

    return {found.value for found in _amounts(_mask(_normalize(text)))}


def parse_tally(text: str, today: date) -> Query | None:
    """r157: 「…」 (view count, the item in `word`) and 「…
」 (view most). Without a period it is this month. 11/27:
    the first was answered by the model from the chat, the second as the
    month's total. A 「…」 about anything but spending (提醒、運動) is not
    taken; whether the word is ever in the ledger the flow decides."""

    said = re.sub(r"\s+", "", _normalize(text)).strip("。！!～~?？")
    if not said or len(said) > 40 or _URL_RE.search(said) or _NOT_TALLY_RE.search(said):
        return None
    times, most = _TIMES_RE.search(said), _MOST_RE.search(said)
    if not (times or most) or _REMINDER_RE.search(said) or _FUTURE_RE.search(said):
        return None
    period = _RANGE_RE.search(said)
    rest = said
    for found in (period, times, most, _ASK_RE.search(said)):
        if found is not None:
            rest = rest.replace(found.group(0), " ", 1)
    rest = re.sub(r"\s+", "", _TALLY_FILLER_RE.sub(" ", _ASK_LEAD_RE.sub("", rest.strip())))
    verb = next((v for v in _TALLY_VERBS if v in rest or (most and v in most.group(0))), "")
    meal = meal_of(rest)
    rest = _MEAL_WORD_RE.sub("", rest)
    named = category_named(rest) if rest and rest not in _TALLY_VERBS else None
    if named is None and rest:
        bare = re.sub("|".join(_TALLY_VERBS), "", rest)
        named = category_named(bare) if bare else None
        rest = "" if named else bare
    else:
        rest = ""
    try:
        if period is not None:
            start, end, label, whole = _range(period, today)
        else:
            this_month = month_query(today.year, today.month, today)
            start, end, label, whole = this_month.start, this_month.end, this_month.label, True
    except ValueError:
        return None
    category, subcategory = (named[1], named[2]) if named else ("", "")
    if meal:
        category, subcategory = "餐飲", meal
    if most:
        if rest:
            return None
        if not category:
            if verb == "吃":
                category = "餐飲"
            elif verb == "喝":
                category, subcategory = "餐飲", "飲料"
            elif verb != "買":
                return None
        return Query("most", start, end, label, category, subcategory, month=whole, verb=verb)
    if not (rest or category) or len(rest) > 12 or re.search(r"[0-9]", rest):
        return None
    # Spending is said with what was done (吃了幾次、去了幾次) or its category;
    # 「…」 is neither.
    if not (verb or category):
        return None
    return Query("count", start, end, label, category, subcategory, rest, whole, verb)


def asks_for_list(text: str) -> bool:
    """「…」「…」: the entries, not the sum."""

    return bool(_LISTED_RE.search(_normalize(text)))


_YEAR_SAID_RE = re.compile(r"20\d{2}\s*(?:年|[/.-])|去年|前年|今年|明年")


# What makes a period's name another's: 「…」「…」, 「…」「…」
# 「…」.
_MORE_BEFORE = "上大"
_MORE_AFTER = "一二三四五六日天末初底中旬0123456789"


def period_said(text: str, today: date) -> tuple[date, date] | None:
    """r179: the first and last day of the one period a message names (「…」
    「…」「…」), as parse_query works it out. Which days that is is
    arithmetic: the model, asked to delete 「…」 on 12/1, gave
    2023-11-24 to 11-30. None when the words name none, or more than one."""

    said = re.sub(r"\s+", "", _normalize(text))
    found = list(_RANGE_RE.finditer(said))
    if len(found) != 1:
        return None
    start, end = found[0].span()
    if said[max(0, start - 1):start] in tuple(_MORE_BEFORE) or said[end:end + 1] in tuple(
        _MORE_AFTER
    ):
        return None
    query = parse_query(f"{found[0].group(0)}花了多少", today)
    return (query.start, query.end - timedelta(days=1)) if query is not None else None


def names_year(text: str) -> bool:
    return bool(_YEAR_SAID_RE.search(_normalize(text)))


def anchor_period(first: date, last: date, today: date) -> tuple[date, date]:
    """r157: a period the model read from words with no year, put in the
    year the words mean (looking back, as parse_query reads them). Groq gave
    「…」 on 2026-11-27 as 2023-11. A period in this year is left as read
    (one still ahead is turned down by its caller, not moved a year back)."""

    if first.year == today.year:
        return first, last
    start = _looking_back(None, first.month, first.day, today) or first
    year = start.year if (last.month, last.day) >= (first.month, first.day) else start.year + 1
    end = _safe_date(year, last.month, last.day) or last
    return start, end


def anchor_day(day: date, today: date) -> date:
    """anchor_period for one day."""

    if day.year == today.year:
        return day
    return _looking_back(None, day.month, day.day, today) or day


# --- what Gemini read, when the local reading found nothing (r138) -----------------


def draft_from(
    item: str, amount: float, kind: Kind, day: date, learned: list[Learned]
) -> Draft | None:
    """An entry from Gemini's reading, held to the local reading's limits:
    a real amount within MAX_AMOUNT; the caller checks the day."""

    try:
        value = Decimal(str(amount)).quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError):
        return None
    if not 0 < value <= MAX_AMOUNT:
        return None
    item = re.sub(r"\s+", " ", item).strip()[:MAX_ITEM]
    if item:
        _, category, subcategory, known, _ = _classify(item, kind, learned)
    else:
        category = OTHER_INCOME if kind == "income" else OTHER_EXPENSE
        subcategory, known = "", False
    return Draft(
        kind=kind,
        amount=value,
        item=item,
        category=category,
        subcategory=subcategory,
        merchant=merchant_of(item),
        occurred_on=day,
        known_category=known,
    )


def query_from(first: date, last: date, word: str, today: date) -> Query | None:
    """A ledger question from Gemini's reading: a period and maybe a
    category or an item (「…」)."""

    if last < first or first > today or (last - first).days > 400:
        return None
    end = last + timedelta(days=1)
    whole = first.day == 1 and end == next_month_start(first)
    if whole:
        label = month_query(first.year, first.month, today).label
    elif first == last:
        label = day_label(first, today)
    else:
        label = f"{first.month}/{first.day}–{last.month}/{last.day}"
    word = re.sub(r"\s+", "", word)
    named = category_named(word) if word else None
    if named is not None:
        return Query("category", first, end, label, named[1], named[2], month=whole)
    if word:
        return Query("category", first, end, label, word=word, month=whole)
    if first == last:
        return Query("day", first, end, label)
    return Query("period", first, end, label, month=whole)


# --- budgets (r170) ------------------------------------------------------------------
#
# A monthly budget for one expense category or for all spending (category
# ""), kept month after month (docs/ai/LEDGER_PLAN.md, the second version;
# the user 11/29: 「…」). The plain ways of saying it are read here; the
# rest the reading model reads (understanding: budget_money), checked the
# same way.

BUDGET_WORD = "預算"
# 「…」「…」 are spending, not a budget.
_SPENT_OUTSIDE_RE = re.compile(r"預算外|超出預算|超過預算|超支")
_TOTAL_WORDS = frozenset({"", "總", "總共", "整體", "全部", "所有", "全", "整個", "每月"})
_BUDGET_MONTH = r"(?:每個?月|這個?月|本月|一個月|每月|月)?"
_BUDGET_WHAT = r"(?P<cat>[^\d\s，,。！!？?：:=]{0,8}?)"
_BUDGET_SET_RE = re.compile(
    rf"^(?:請|幫我)?(?:設定|設成|設|把|將)?{_BUDGET_MONTH}{_BUDGET_WHAT}(?:的)?{_BUDGET_MONTH}預算"
    r"(?:是|為|設為|設成|設定為|設定成|設定|設|改成|改為|改|調成|調到|調整為|調整成|定為|定在|訂為|"
    # 「…」 keeps its comma (the pick buttons write amounts so).
    r"=|：|:)?\s*(?P<amount>[^，。！!？?]+?)\s*(?:就好|好了|吧|喔|唷)?[。！!]*$"
)
_BUDGET_SHOW_RE = re.compile(
    rf"^(?:看|查|查看|列出|看一下|我的|我)?{_BUDGET_MONTH}{_BUDGET_WHAT}(?:的)?{_BUDGET_MONTH}預算"
    r"(?:還剩多少|還剩下多少|剩多少|剩下多少|還有多少|用了多少|用多少了?|用到多少|是多少|多少|"
    r"如何|怎麼樣|怎樣|狀況|情況|進度|有哪些|設了哪些|有多少)?(?:呢|啊|嗎)?[?？。！!]*$"
)
_BUDGET_SHOW_LEFT_RE = re.compile(r"^(?:還剩|剩下?)多少預算[?？]*$")
_BUDGET_CLEAR_RE = re.compile(
    rf"^(?:請|幫我)?(?:取消|刪除|刪掉|移除|不要|拿掉|清除|清掉){_BUDGET_MONTH}{_BUDGET_WHAT}"
    rf"(?:的)?{_BUDGET_MONTH}預算(?:了)?[。！!]*$"
)
_BUDGET_CLEAR_AFTER_RE = re.compile(
    rf"^{_BUDGET_MONTH}{_BUDGET_WHAT}(?:的)?{_BUDGET_MONTH}預算"
    r"(?:取消|刪除|刪掉|不用了|不要了|拿掉)(?:了)?[。！!]*$"
)


@dataclass(frozen=True)
class BudgetCommand:
    """「…」 (set), 「…」 (show), 「…」
    (clear). category "" is all spending; None a word that names no expense
    category (asked about); subcategory the part said (「…」 is 餐飲's)."""

    action: Literal["set", "show", "clear"]
    category: str | None
    said: str = ""
    subcategory: str = ""
    amount_minor: int = 0


def mentions_budget(text: str) -> bool:
    """A budget is talked about -- not spending outside one."""

    return BUDGET_WORD in text and not _SPENT_OUTSIDE_RE.search(text)


# What a limit on spending is said with (「…」「…」「…
# 」). The reading model took 「…」 for a budget (11/29):
# saving is no limit on spending.
_SPENDING_LIMIT_RE = re.compile(
    r"預算|花|用|支出|開銷|開支|消費|控制|不要超過|不超過|別超過|最多|上限|額度|省"
)


def talks_of_spending(text: str) -> bool:
    """r170: the words are about a limit on spending -- what a budget the
    model read must be said with."""

    return bool(_SPENDING_LIMIT_RE.search(_normalize(text)))


def budget_category(said: str) -> tuple[str | None, str]:
    """…"" for the whole
    month, None for words that name no expense category."""

    word = re.sub(r"^的+|的+$", "", _normalize(said)).strip()
    if word in _TOTAL_WORDS:
        return "", ""
    named = category_named(word)
    if named is not None and named[0] == "expense":
        return named[1], named[2]
    return None, ""


def _one_amount(text: str) -> Decimal | None:
    """The amount when the words are that amount and nothing else."""

    found = _amounts(text)
    if len(found) != 1:
        return None
    rest = (text[:found[0].start] + text[found[0].end:]).strip(" 元塊整")
    return found[0].value if not rest else None


def parse_budget(text: str) -> BudgetCommand | None:
    raw = re.sub(r"\s+", " ", _normalize(text)).strip()
    if not mentions_budget(raw) or len(raw) > 40:
        return None
    compact = raw.replace(" ", "")
    for pattern in (_BUDGET_CLEAR_RE, _BUDGET_CLEAR_AFTER_RE):
        found = pattern.match(compact)
        if found:
            category, sub = budget_category(found.group("cat"))
            return BudgetCommand("clear", category, found.group("cat"), sub)
    found = _BUDGET_SET_RE.match(raw)
    if found:
        value = _one_amount(found.group("amount"))
        if value is not None:
            category, sub = budget_category(found.group("cat"))
            minor = int((value * 100).to_integral_value())
            return BudgetCommand("set", category, found.group("cat"), sub, minor)
    if _BUDGET_SHOW_LEFT_RE.match(compact):
        return BudgetCommand("show", "")
    found = _BUDGET_SHOW_RE.match(compact)
    if found:
        category, sub = budget_category(found.group("cat"))
        return BudgetCommand("show", category, found.group("cat"), sub)
    return None
