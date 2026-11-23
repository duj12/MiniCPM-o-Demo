"""数据集标签 → schema 枚举，以及 Qwen3-Omni 中文文本 → schema 枚举。

三条映射，别混：

1. **数据集真值 → 枚举**（``MERCI_EMOTION`` / ``MPII_ACTIVITY`` / …）。
   映射不到的标签记为 ``UNMAPPABLE`` —— 不计分，只报模型预测分布。
2. **A 臂中文文本 → 枚举**（``omni_text_to_preds``）。Qwen3-Omni 吐的是自由
   文本（E0），要把「画面中央偏左」「单人」「室内走廊」落到枚举上才比得了。
   ⚠️ 这是 A 臂的**固有上限**：它的中文词表本身就窄（情绪只有 6 个词），
   低分首先反映提示词设计，不是模型能力。
3. **E2 → 预测**（``e2_to_preds``）。B 臂的枚举槽位直接取自 state head，
   只有 ``ENV.objects`` 这类自由文本槽位回到 Omni 短文本里抠关键词。

枚举定义严格照 ``orchestrator/docs/Social_State_Schema_v2_1_Lite.md``。
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

#: 映射不到的 GT（如 MERCI 的 disgust）。不计分。
UNMAPPABLE = "__unmappable__"

# --------------------------------------------------------------------------- #
#  枚举（唯一定义，metrics / report 都从这里拿）
# --------------------------------------------------------------------------- #

SLOT_ENUMS: Dict[str, Tuple[str, ...]] = {
    "ATTENTION.orientation": ("facing_camera", "angled", "sideways",
                              "back_to_camera", "unknown"),
    "ATTENTION.gaze": ("at_camera", "at_screen", "at_person", "at_object",
                       "wandering", "unknown"),
    "ACTION.type": ("nod", "shake_head", "wave", "point", "thumbs_up",
                    "raise_hand", "clap", "hand_over_object", "other", "none"),
    "EMOTION.visual": ("happy", "satisfied", "neutral", "confused",
                       "dissatisfied", "impatient", "angry", "sad",
                       "surprised", "other", "unknown"),
    "BEHAVIOR.posture": ("standing", "sitting", "squatting", "bending",
                         "lying", "unknown"),
    "BEHAVIOR.motion": ("stationary", "walking", "approaching", "moving_away",
                        "turning", "moving_sideways", "unknown"),
    "BEHAVIOR.activity": ("using_phone", "reading_or_viewing", "working",
                          "observing_object", "other", "unknown"),
    "ENV.scene": ("home", "office", "meeting_room", "store", "exhibition",
                  "corridor", "street", "public_space", "nature", "vehicle",
                  "other", "unknown"),
    "ENV.lighting": ("bright", "normal", "dim", "backlit", "unknown"),
    "POSITION.region": ("top_left", "top_center", "top_right",
                        "middle_left", "center", "middle_right",
                        "bottom_left", "bottom_center", "bottom_right",
                        "unknown"),
}

#: 数值槽位（不按分类指标算，用精确匹配 + MAE）。
NUMERIC_SLOTS = ("RELATION.person_count",)
#: 集合槽位（按逐物体的 binary P/R/F1 算）。
SET_SLOTS = ("ENV.objects",)

#: 预测侧的哨兵：模型没给结论。
PRED_MISSING = "__missing__"

# --------------------------------------------------------------------------- #
#  1) 数据集真值 → 枚举
# --------------------------------------------------------------------------- #

#: MERCI-plus ``emotion_visual``（7 类 FER）→ schema。
#: disgust / fear 在 schema 里没有对应枚举 ⇒ ``UNMAPPABLE``。
MERCI_EMOTION: Dict[str, str] = {
    "happy": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "surprise": "surprised",
    "disgust": UNMAPPABLE,
    "fear": UNMAPPABLE,
}

#: MPII 410 个活动 → ``BEHAVIOR.activity``。只收**明确**能落进枚举的，
#: 其余不映射（该图不评 activity，而不是硬塞 ``other`` —— 否则 410 类里
#: 400 个都算 other，指标会被稀释成"猜 other 就对"）。
#: 键是 MPII ``act_name`` 的小写形式（子串匹配）。
MPII_ACTIVITY: Dict[str, str] = {
    "phoning": "using_phone",
    "texting": "using_phone",
    "talking on the phone": "using_phone",
    "using a phone": "using_phone",
    "using phone": "using_phone",
    "reading": "reading_or_viewing",
    "watching tv": "reading_or_viewing",
    "watching television": "reading_or_viewing",
    "using a computer": "working",
    "using computer": "working",
    "typing": "working",
    "typing on a computer": "working",
    "working on a computer": "working",
    "playing computer games": "working",
}

#: 人工抽检 CSV 的列（也是 manual 数据集能评的槽位）。
MANUAL_SLOTS = ("ATTENTION.gaze", "ENV.scene", "ACTION.type",
                "BEHAVIOR.posture", "EMOTION.visual")


def mpii_activity(name: str) -> Optional[str]:
    """MPII 活动名 → ``BEHAVIOR.activity``；映射不到返回 ``None``（不评）。"""
    s = (name or "").strip().lower()
    for key, val in MPII_ACTIVITY.items():
        if key in s:
            return val
    return None


#: 物体词表（COCO/ADE20K 的英文类名 ↔ 中文说法）。
#: 只收**室内交互**相关、两个数据集都有的少数几类 —— ``ENV.objects`` 的
#: 真值意义在于"关键物体在不在"，不是罗列全部物体。
OBJECT_VOCAB: Dict[str, Tuple[str, ...]] = {
    "person": ("人", "人物", "行人"),
    "chair": ("椅子", "座椅", "凳子", "折叠椅"),
    "table": ("桌子", "餐桌", "书桌", "茶几", "桌"),
    "cup": ("杯子", "水杯", "马克杯"),
    "bottle": ("瓶子", "水瓶", "瓶装"),
    "laptop": ("笔记本电脑", "电脑"),
    "cell phone": ("手机",),
    "book": ("书", "书本", "资料"),
    "tv": ("电视", "显示器", "屏幕", "大屏"),
    "keyboard": ("键盘",),
}

#: ADE20K 里同一概念的类名（objectInfo150.txt 的 name 字段）。
ADE20K_OBJECTS: Dict[str, Tuple[str, ...]] = {
    "chair": ("chair",),
    "table": ("table",),
    "cup": ("cup", "glass"),
    "bottle": ("bottle",),
    "laptop": ("laptop", "computer", "monitor", "screen"),
    "cell phone": ("phone", "telephone", "cell phone"),
    "book": ("book",),
    "tv": ("television", "monitor", "screen"),
    "keyboard": ("keyboard",),
    "shelf": ("shelf",),
    "door": ("door",),
    "window": ("windowpane", "window"),
}


#: ADE20K ``sceneCategories.txt`` 的场景类 → schema ``ENV.scene``。
#: **只收语义明确的**：``misc`` / ``exterior`` / ``natural`` / ``building_facade``
#: / ``skyscraper`` 这类模糊桶一律不映射（该图不评 scene，而不是硬猜）。
ADE20K_SCENE: Dict[str, str] = {
    # 家
    "bedroom": "home", "living_room": "home", "bathroom": "home",
    "kitchen": "home", "dining_room": "home", "game_room": "home",
    "poolroom_home": "home", "attic": "home", "parlor": "home",
    "closet": "home", "childs_room": "home", "nursery": "home",
    "garage_indoor": "home", "house": "home", "dorm_room": "home",
    "basement": "home", "pantry": "home", "playroom": "home",
    "home_theater": "home", "television_room": "home", "sunroom": "home",
    "sewing_room": "home", "kitchenette": "home", "dinette_home": "home",
    "dining_area": "home", "atrium_home": "home", "cottage": "home",
    # 办公 / 会议
    "office": "office", "home_office": "office",
    "office_cubicles": "office", "computer_room": "office",
    "server_room": "office",
    "conference_room": "meeting_room", "conference_hall": "meeting_room",
    "conference_center": "meeting_room",
    # 商店
    "shop": "store", "supermarket": "store", "shoe_shop": "store",
    "clothing_store": "store", "dress_shop": "store", "drugstore": "store",
    "pharmacy": "store", "general_store_indoor": "store",
    "bookstore": "store", "jewelry_shop": "store",
    "florist_shop_indoor": "store", "music_store": "store",
    "gift_shop": "store", "hardware_store": "store", "toyshop": "store",
    "thriftshop": "store", "liquor_store_indoor": "store",
    "convenience_store_indoor": "store", "butchers_shop": "store",
    "candy_store": "store", "videostore": "store",
    # 展陈
    "art_gallery": "exhibition", "museum_indoor": "exhibition",
    "exhibition_hall": "exhibition", "science_museum": "exhibition",
    "natural_history_museum": "exhibition", "museum_outdoor": "exhibition",
    # 走廊
    "corridor": "corridor", "hallway": "corridor", "staircase": "corridor",
    "elevator_interior": "corridor", "elevator_lobby": "corridor",
    "entrance_hall": "corridor", "vestibule": "corridor",
    # 街道
    "street": "street", "highway": "street", "alley": "street",
    "road": "street", "crosswalk": "street", "sidewalk": "street",
    "parking_lot": "street", "freeway": "street", "overpass": "street",
    "pavement": "street", "driveway": "street", "one-way_street": "street",
    "streetcar_track": "street", "road_cut": "street", "byroad": "street",
    # 公共场所
    "waiting_room": "public_space", "lobby": "public_space",
    "reception": "public_space", "airport_terminal": "public_space",
    "auditorium": "public_space", "gymnasium_indoor": "public_space",
    "stadium_outdoor": "public_space", "plaza": "public_space",
    "market_indoor": "public_space", "shopping_mall_indoor": "public_space",
    "food_court": "public_space", "cafeteria": "public_space",
    "library_indoor": "public_space", "amusement_park": "public_space",
    "playground": "public_space", "park": "public_space",
    "bus_station_indoor": "public_space",
    "train_station_outdoor": "public_space", "promenade": "public_space",
    "courtyard": "public_space",
    # 自然
    "mountain": "nature", "mountain_snowy": "nature",
    "broadleaf": "nature", "needleleaf": "nature", "coast": "nature",
    "beach": "nature", "pasture": "nature", "river": "nature",
    "wild": "nature", "forest_path": "nature", "forest_road": "nature",
    "cultivated": "nature", "ocean": "nature", "pond": "nature",
    "glacier": "nature", "meadow": "nature", "woodland": "nature",
    "swamp": "nature", "marsh": "nature", "valley": "nature",
    "hill": "nature", "cliff": "nature", "canyon": "nature",
    "waterfall": "nature", "garden": "nature",
    "botanical_garden": "nature", "vineyard": "nature",
    "orchard": "nature", "corn_field": "nature", "rice_paddy": "nature",
    "wheat_field": "nature", "savanna": "nature", "tundra": "nature",
    "badlands": "nature", "islet": "nature", "bay": "nature",
    "fjord": "nature", "desert_road": "nature",
    # 交通工具内
    "car_interior": "vehicle", "bus_interior": "vehicle",
    "train_interior": "vehicle", "airplane_cabin": "vehicle",
    "van_interior": "vehicle", "cockpit": "vehicle",
    "subway_interior": "vehicle", "limousine_interior": "vehicle",
    "dining_car": "vehicle",
}


def objects_from_text(text: str) -> List[str]:
    """自由文本 → 词表里的物体集合。

    用于 A 臂的 ``ENV`` 行和 B 臂的 desc-only ``ENV`` 行 —— 两边都是中文
    关键词串，所以同一套规则，比较是公平的。
    """
    s = text or ""
    hits = []
    for eng, words in OBJECT_VOCAB.items():
        if any(w in s for w in words):
            hits.append(eng)
    return hits


# --------------------------------------------------------------------------- #
#  2) A 臂（Qwen3-Omni 8 键中文文本）→ 枚举
# --------------------------------------------------------------------------- #

#: 顺序敏感：列表里**先命中先返回**，所以更具体的词必须排在前面。
_ORIENT = [
    ("背对", "back_to_camera"), ("背向", "back_to_camera"),
    ("侧身", "sideways"), ("侧对", "sideways"), ("斜对", "angled"),
    ("面向屏幕", "facing_camera"), ("面向镜头", "facing_camera"),
    ("面对镜头", "facing_camera"), ("注视镜头", "facing_camera"),
    ("正对", "facing_camera"), ("面向", "facing_camera"),
    ("不可见", "unknown"), ("不确定", "unknown"),
]
_GAZE = [
    ("注视镜头", "at_camera"), ("看镜头", "at_camera"), ("看向镜头", "at_camera"),
    ("看屏幕", "at_screen"), ("注视屏幕", "at_screen"), ("看显示器", "at_screen"),
    ("看对方", "at_person"), ("看向对方", "at_person"),
    ("看别处", "wandering"), ("注意力在别处", "wandering"), ("四处", "wandering"),
    ("不可见", "unknown"), ("不确定", "unknown"),
]
_ACTION = [
    ("点头", "nod"), ("摇头", "shake_head"), ("竖大拇指", "thumbs_up"),
    ("点赞", "thumbs_up"), ("挥手", "wave"), ("招手", "wave"),
    ("鼓掌", "clap"), ("指向", "point"), ("指着", "point"),
    ("举手", "raise_hand"), ("递交", "hand_over_object"),
    ("递过", "hand_over_object"), ("交出", "hand_over_object"),
    ("无", "none"),
]
_EMOTION = [
    ("满意", "satisfied"), ("高兴", "happy"), ("开心", "happy"),
    ("愉快", "happy"), ("愤怒", "angry"), ("生气", "angry"),
    ("不耐烦", "impatient"), ("平静", "neutral"), ("中性", "neutral"),
    ("悲伤", "sad"), ("难过", "sad"), ("惊讶", "surprised"),
    ("困惑", "confused"), ("疑惑", "confused"), ("不满", "dissatisfied"),
    ("不可见", "unknown"),
]
_POSTURE = [
    ("站立", "standing"), ("站着", "standing"), ("坐", "sitting"),
    ("蹲", "squatting"), ("弯腰", "bending"), ("俯身", "bending"),
    ("前倾", "bending"), ("躺", "lying"),
]
_MOTION = [
    ("走近", "approaching"), ("靠近", "approaching"), ("接近", "approaching"),
    ("远离", "moving_away"), ("离开", "moving_away"),
    ("转身", "turning"), ("横向", "moving_sideways"), ("侧移", "moving_sideways"),
    ("行走", "walking"), ("走动", "walking"), ("步伐", "walking"),
    ("保持", "stationary"), ("静止", "stationary"), ("不动", "stationary"),
]
_ACTIVITY = [
    ("打电话", "using_phone"), ("手机", "using_phone"),
    ("阅读", "reading_or_viewing"), ("看书", "reading_or_viewing"),
    ("观看", "reading_or_viewing"),
    ("工作", "working"), ("办公", "working"), ("操作电脑", "working"),
    ("打字", "working"),
    ("观察", "observing_object"), ("端详", "observing_object"),
    ("展品", "observing_object"),
]
_SCENE = [
    ("展厅", "exhibition"), ("展览", "exhibition"), ("展台", "exhibition"),
    ("会议", "meeting_room"),
    ("办公", "office"),
    ("商店", "store"), ("店铺", "store"), ("门店", "store"),
    ("超市", "store"), ("柜台", "store"),
    ("走廊", "corridor"), ("过道", "corridor"), ("通道", "corridor"),
    ("街道", "street"), ("马路", "street"), ("路口", "street"),
    ("广场", "public_space"), ("公共场所", "public_space"),
    ("商场", "public_space"), ("公园", "public_space"),
    ("树林", "nature"), ("草地", "nature"), ("海边", "nature"),
    ("自然", "nature"), ("户外", "nature"),
    ("车内", "vehicle"), ("汽车内", "vehicle"),
    ("客厅", "home"), ("卧室", "home"), ("厨房", "home"),
    ("家居", "home"), ("家里", "home"),
]
_LIGHTING = [
    ("逆光", "backlit"), ("明亮", "bright"), ("充足", "bright"),
    ("昏暗", "dim"), ("偏暗", "dim"), ("较暗", "dim"), ("光线暗", "dim"),
    ("正常", "normal"), ("适中", "normal"), ("自然", "normal"),
]

_COUNT_WORDS = [("单人", 1), ("一人", 1), ("两人", 2), ("二人", 2),
                ("三人", 3), ("四人", 4), ("无人", 0)]


def _first_hit(text: str, table) -> Optional[str]:
    s = text or ""
    for key, val in table:
        if key in s:
            return val
    return None


def _parse_person_count(value: str) -> Optional[int]:
    s = value or ""
    for word, n in _COUNT_WORDS:
        if word in s:
            return n
    m = re.search(r"(\d+)\s*(?:人|个人|位)", s)
    if m:
        return int(m.group(1))
    return None


def _parse_region(value: str) -> Optional[str]:
    s = value or ""
    if not s:
        return None
    # 「偏左/偏右」优先：'画面中央偏左' 应落在左中格，不是正中。
    if "偏左" in s:
        return "middle_left"
    if "偏右" in s:
        return "middle_right"
    # 紧凑方位词（'左下角'、'右上'）
    for word, lab in (("左上", "top_left"), ("上中", "top_center"),
                      ("右上", "top_right"), ("左中", "middle_left"),
                      ("右中", "middle_right"), ("左下", "bottom_left"),
                      ("下中", "bottom_center"), ("右下", "bottom_right"),
                      ("中央", "center"), ("中间", "center"),
                      ("正中", "center"), ("居中", "center")):
        if word in s:
            return lab
    vert = "middle"
    if any(w in s for w in ("上方", "上部", "顶部", "画面上")):
        vert = "top"
    elif any(w in s for w in ("下方", "下部", "底部", "画面下")):
        vert = "bottom"
    horiz = None
    # 先判「偏左/左侧」再看「中央」：'画面中央偏左' 应该落在左侧格。
    if any(w in s for w in ("偏左", "左侧", "左边", "画面左")):
        horiz = "left"
    elif any(w in s for w in ("偏右", "右侧", "右边", "画面右")):
        horiz = "right"
    elif any(w in s for w in ("中央", "中间", "正中", "居中")):
        horiz = "center"
    if horiz is None:
        return None
    if vert == "middle":
        return {"left": "middle_left", "center": "center",
                "right": "middle_right"}[horiz]
    return {"top": {"left": "top_left", "center": "top_center",
                    "right": "top_right"},
            "bottom": {"left": "bottom_left", "center": "bottom_center",
                       "right": "bottom_right"}}[vert][horiz]


def omni_text_to_preds(state: Dict[str, str]) -> Dict[str, Any]:
    """A 臂：``parse_state`` 的 8 键文本 → 槽位预测。

    缺键 → ``PRED_MISSING``（metrics 里单独计 coverage，不计为错判）。
    """
    out: Dict[str, Any] = {}
    attn = state.get("ATTENTION") or ""
    out["ATTENTION.orientation"] = _first_hit(attn, _ORIENT) or PRED_MISSING
    out["ATTENTION.gaze"] = _first_hit(attn, _GAZE) or PRED_MISSING

    act = state.get("ACTION") or ""
    out["ACTION.type"] = _first_hit(act, _ACTION) or PRED_MISSING

    emo = state.get("EMOTION") or ""
    out["EMOTION.visual"] = _first_hit(emo, _EMOTION) or PRED_MISSING

    beh = state.get("BEHAVIOR") or ""
    out["BEHAVIOR.posture"] = _first_hit(beh, _POSTURE) or PRED_MISSING
    out["BEHAVIOR.motion"] = _first_hit(beh, _MOTION) or PRED_MISSING
    out["BEHAVIOR.activity"] = _first_hit(beh, _ACTIVITY) or PRED_MISSING

    rel = state.get("RELATION") or ""
    pc = _parse_person_count(rel)
    out["RELATION.person_count"] = pc if pc is not None else PRED_MISSING

    env = state.get("ENV") or ""
    out["ENV.scene"] = _first_hit(env, _SCENE) or PRED_MISSING
    out["ENV.lighting"] = _first_hit(env, _LIGHTING) or PRED_MISSING
    out["ENV.objects"] = objects_from_text(env)

    pos = state.get("POSITION") or ""
    out["POSITION.region"] = _parse_region(pos) or PRED_MISSING
    return out


# --------------------------------------------------------------------------- #
#  3) E2 → 预测（B 臂）
# --------------------------------------------------------------------------- #

def _e2_label(e2: Dict[str, Any], key: str, sub: str) -> Optional[str]:
    node = (e2.get(key) or {}).get(sub)
    if isinstance(node, dict):
        v = node.get("label")
        return str(v) if v else None
    return None


def e2_to_preds(e2: Dict[str, Any], desc_state: Dict[str, str]) -> Dict[str, Any]:
    """B 臂：state head 的 E2 + Omni desc-only 文本 → 槽位预测。

    ``ENV.objects`` 只在文本里（E2 的 objects 是自由文本，state head 不填），
    所以用 desc 的 ``ENV`` 行抠关键词 —— 与 A 臂同一套规则。
    """
    out: Dict[str, Any] = {
        "ATTENTION.orientation": _e2_label(e2, "ATTENTION", "orientation"),
        "ATTENTION.gaze": _e2_label(e2, "ATTENTION", "gaze"),
        "EMOTION.visual": _e2_label(e2, "EMOTION", "visual"),
        "BEHAVIOR.posture": _e2_label(e2, "BEHAVIOR", "posture"),
        "BEHAVIOR.motion": _e2_label(e2, "BEHAVIOR", "motion"),
        "BEHAVIOR.activity": _e2_label(e2, "BEHAVIOR", "activity"),
        "ENV.scene": _e2_label(e2, "ENV", "scene"),
        "ENV.lighting": _e2_label(e2, "ENV", "lighting"),
        "POSITION.region": _e2_label(e2, "POSITION", "region"),
    }
    events = (e2.get("ACTION") or {}).get("events")
    if events is None:
        out["ACTION.type"] = PRED_MISSING
    elif not events:
        out["ACTION.type"] = "none"
    else:
        out["ACTION.type"] = str(events[0].get("type") or PRED_MISSING)

    pc = (e2.get("RELATION") or {}).get("person_count")
    out["RELATION.person_count"] = int(pc) if isinstance(pc, int) else PRED_MISSING

    out["ENV.objects"] = objects_from_text(
        desc_state.get("ENV", "") + " " + desc_state.get("FEATURE", ""))
    return {k: (v if v is not None else PRED_MISSING) for k, v in out.items()}


# --------------------------------------------------------------------------- #
#  派生判定（粗粒度 GT 用）
# --------------------------------------------------------------------------- #

def facing_camera_binary(pred: Any) -> str:
    """``ATTENTION.orientation`` → 二值「是否正对镜头」（WIDER 的 pose 只有两档）。"""
    return "facing_camera" if pred == "facing_camera" else "not_facing_camera"


__all__ = [
    "UNMAPPABLE", "PRED_MISSING", "SLOT_ENUMS", "NUMERIC_SLOTS", "SET_SLOTS",
    "MERCI_EMOTION", "MPII_ACTIVITY", "MANUAL_SLOTS", "OBJECT_VOCAB",
    "ADE20K_OBJECTS", "ADE20K_SCENE", "mpii_activity", "objects_from_text",
    "omni_text_to_preds", "e2_to_preds", "facing_camera_binary",
]
