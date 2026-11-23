"""``metrics.json`` → ``report.md``（给人看的汇报稿）。

    python -m orchestrator.tools.vlm_jev_eval.report \
        --metrics .../metrics/metrics.json --pred .../predictions.jsonl \
        --out .../reports/report.md

报告口径：**按 (数据集, 槽位) 并列**，不给跨数据集的合成总分 —— 样本定义
不同，加在一起没有意义。
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, Dict, List

DATASET_TITLE = {
    "coco": "COCO val2017",
    "ade20k": "ADE20K 2016 val",
    "wider": "WIDER FACE val",
    "mpii": "MPII Human Pose",
    "merci": "MERCI-plus",
    "manual": "人工抽检",
}

GT_QUALITY_NOTE = {
    "exact": "数据集精确标注",
    "auto": "几何/像素自动派生",
    "coarse_binary": "粗二值（WIDER 属性）",
    "manual": "人工标注（单标注者）",
    "unmappable": "不可映射，不计分",
}

LIMITATIONS = """\
1. **FEATURE 没有 canonical 真值**（自由文本：性别/年龄/穿着）。本报告只统计
   它的有效输出率与跨拍漂移，不计算准确率。
2. `ATTENTION.orientation` 在 WIDER 上只有 `frontal / typical` 两档，因此
   只能评「**是否正对镜头**」，分不出 angled / sideways / back_to_camera。
3. `ENV.lighting` 的 WIDER `illumination` 是"光照是否夸张"，与 schema 的
   bright/normal/dim 只是粗对应；COCO/ADE20K 的光照真值由**平均亮度**自动
   派生，非人工。
4. `BEHAVIOR.posture` 的 COCO/MPII 真值由 16/17 关节几何**自动派生**
   （站/坐/躺），本身有误差；报出的数字是"该几何判据"下的准确率。
5. `BEHAVIOR.motion` 默认无 GT（需要可选 Charades，本次未下载）。
6. MERCI 官方 test split 96 条里 80 条 neutral、15 条 disgust（不可映射）、
   1 条 happy，per-class 几乎无意义；所以同时给全量结果。
7. A 臂提示词的中文情绪词表只有 6 个（满意/高兴/愤怒/不耐烦/平静/不可见），
   **结构上就说不出 sad / surprised / confused / dissatisfied** —— A 在该
   槽位的低分首先是提示词上限，不是模型能力结论。
8. `POSITION.region` 只对「画面中最大的那个人」评分；多人远景（WIDER 人群图）
   不评 POSITION。
9. 人工抽检是**单标注者**，未做第二人复核。
10. `ENV.objects` 的"不在场"来自数据集标注缺省，不等于画面上真的没有该物体；
    该槽位主要看 precision。
11. 数据集之间**不可相加**成一个总分。
12. 人工抽检的标注规则：只标「画面里最显著的那个人」；看不清就**留空**
    （留空 = 该帧不评该槽位，不进分母，所以各槽位的 n 不同）。`ATTENTION.gaze`
    只分「明显看镜头 → at_camera」与「明显看别处 → wandering」两档，看别处时
    分不出 at_person / at_object；戴墨镜、背对镜头、远景小人一律留空。
    帧来源 60% COCO 原图 + 40% WIDER 人脸裁剪，后者只能评脸部和近景属性。
"""


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _coverage_table(met: Dict[str, Any]) -> List[str]:
    lines = ["| 数据集 | 槽位 | GT 质量 | n(A) | cov A | acc A | n(B) | cov B | acc B |",
             "|---|---|---|---|---|---|---|---|---|"]
    for ds, slots in met.get("A", {}).items():
        for slot, a in sorted(slots.items()):
            b = (met.get("B", {}).get(ds, {}) or {}).get(slot, {})
            qs = a.get("gt_quality") or {}
            qtxt = "、".join(f"{k}:{v}" for k, v in qs.items()) or "—"
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                DATASET_TITLE.get(ds, ds), slot, qtxt,
                _fmt(a.get("n_scored")), _fmt(a.get("coverage")),
                _fmt(a.get("accuracy")),
                _fmt(b.get("n_scored")), _fmt(b.get("coverage")),
                _fmt(b.get("accuracy"))))
    return lines


def _detail(met: Dict[str, Any]) -> List[str]:
    lines = []
    for ds, slots in met.get("A", {}).items():
        lines.append(f"\n### {DATASET_TITLE.get(ds, ds)}\n")
        lines.append("| 槽位 | 指标 | A（Omni 8 键） | B（Omni 两行 + OneJev） | 差值(B−A) |")
        lines.append("|---|---|---|---|---|")
        for slot, a in sorted(slots.items()):
            b = (met.get("B", {}).get(ds, {}) or {}).get(slot)
            if not b:
                continue
            kind = a.get("kind")
            keys = ["accuracy", "macro_f1", "weighted_f1", "coverage",
                    "unknown_rate"]
            if kind == "numeric":
                keys = ["exact_match", "mae", "bucket_accuracy", "coverage"]
            elif kind == "set":
                keys = ["micro_precision", "micro_recall", "micro_f1"]
            for k in keys:
                va, vb = a.get(k), b.get(k)
                d = (round(vb - va, 3) if isinstance(va, (int, float))
                     and isinstance(vb, (int, float)) else None)
                if va is None and vb is None:
                    continue
                lines.append(f"| {slot} | {k} | {_fmt(va)} | {_fmt(vb)} | "
                             f"{_fmt(d)} |")
    return lines


def _confusions(met: Dict[str, Any], min_n: int = 20,
                max_slots: int = 8) -> List[str]:
    lines = ["\n## 混淆矩阵（n ≥ {}，最多 {} 个槽位）\n".format(min_n, max_slots)]
    shown = 0
    for arm in ("A", "B"):
        for ds, slots in met.get(arm, {}).items():
            for slot, m in sorted(slots.items()):
                if m.get("kind") != "categorical" or not m.get("confusion"):
                    continue
                if (m.get("n_scored") or 0) < min_n or shown >= max_slots:
                    continue
                labels = m["labels"]
                lines.append(f"\n**{arm} / {DATASET_TITLE.get(ds, ds)} / {slot}**"
                             f"（n={m['n_scored']}）\n")
                lines.append("| GT ↓ \\ 预测 → | " + " | ".join(labels) + " |")
                lines.append("|---" + "|---" * len(labels) + "|")
                for i, lab in enumerate(labels):
                    lines.append(f"| **{lab}** | "
                                 + " | ".join(str(x) for x in m["confusion"][i])
                                 + " |")
                shown += 1
    return lines


#: FEATURE 行里等同「没说」的值
_EMPTYISH = {"", "不可见", "unknown", "无", "none", "null", "n/a", "未提及"}
#: B 臂的 FEATURE 不在 ``parsed`` 里（desc-only 文本只有 FEATURE / ENV 两行）
_FEATURE_LINE = re.compile(r"(?im)^\s*(?:FEATURE|特征)\s*[:：]\s*(.+?)\s*$")


def _feature_stats(pred_path: str) -> List[str]:
    """FEATURE 没有 canonical 真值 —— 只报**输出覆盖**与平均字数。

    A 臂直接取 ``parsed["FEATURE"]``；B 臂的 ``parsed`` 是空的（desc-only
    文本不是 8 键格式），FEATURE 要从原文里的 ``FEATURE:`` 行抠 ——
    线上 ``merge_vision_text`` 也是拿这一行填 FEATURE（state head 的
    ``FEATURE.appearance`` 实测恒为 null）。
    """
    if not pred_path or not os.path.exists(pred_path):
        return []
    acc: Dict[Any, Dict[str, Any]] = {}
    with open(pred_path, encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (str(row.get("arm")), str(row.get("dataset")))
            a = acc.setdefault(key, {"n": 0, "hit": 0, "chars": 0})
            val = str((row.get("parsed") or {}).get("FEATURE", "")).strip()
            if not val:
                m = _FEATURE_LINE.search(row.get("text") or "")
                if m:
                    val = m.group(1).strip()
            if not val:
                feat = (row.get("e2") or {}).get("FEATURE")
                if isinstance(feat, dict):
                    val = str(feat.get("appearance") or "").strip()
            a["n"] += 1
            if val.lower() not in _EMPTYISH:
                a["hit"] += 1
                a["chars"] += len(val)
    if not acc:
        return []
    out = ["\n## FEATURE 输出覆盖（无真值，不算准确率）\n",
           "| 臂 | 数据集 | n | 有效输出率 | 有效值平均字数 |",
           "|---|---|---|---|---|"]
    for (arm, ds), a in sorted(acc.items()):
        cover = a["hit"] / a["n"] if a["n"] else 0.0
        mean = a["chars"] / a["hit"] if a["hit"] else 0.0
        out.append(f"| {arm} | {DATASET_TITLE.get(ds, ds)} | {a['n']} | "
                   f"{cover:.3f} | {mean:.1f} |")
    return out


def _errors(pred_path: str, per_ds: int = 3) -> List[str]:
    """每个数据集抽几条两臂原文 —— 指标之外的定性对照。"""
    if not pred_path or not os.path.exists(pred_path):
        return ["\n## 原文样例\n\n（未提供 predictions.jsonl）\n"]
    picked: Dict[str, List[str]] = {}
    with open(pred_path, encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            ds = str(row.get("dataset"))
            lst = picked.setdefault(ds, [])
            if len(lst) >= per_ds * 2:
                continue
            text = (row.get("text") or "").replace("\n", " ｜ ")[:200]
            lst.append(f"- `{row.get('sample_id')}` [{row.get('arm')}] {text}")
    lines = ["\n## 原文样例（每数据集各几条）\n"]
    for ds, lst in picked.items():
        lines.append(f"\n**{DATASET_TITLE.get(ds, ds)}**\n")
        lines.extend(lst)
    return lines


def render(met: Dict[str, Any], pred_path: str = "") -> str:
    meta = met.get("_meta", {})
    out = [
        "# 八字段测评报告：Qwen3-Omni vs Omni+OneJev",
        "",
        f"- 样本数：{meta.get('n_samples')}；臂：{meta.get('arms')}；"
        f"数据集：{meta.get('datasets')}；workers：{meta.get('workers')}",
        f"- MERCI split：{meta.get('merci_split')}，"
        f"每 turn 窗口数：{meta.get('merci_windows')}",
        "- 口径：按 (数据集, 槽位) 分别打分，**不合成总分**；"
        "数据集之间不可横向相加。",
        "",
        "## 1. 覆盖与主指标",
        "",
    ]
    out.extend(_coverage_table(met))
    out.append("\n## 2. 逐槽位明细")
    out.extend(_detail(met))
    out.extend(_confusions(met))
    out.extend(_feature_stats(pred_path))
    out.extend(_errors(pred_path))
    out.append("\n## 3. 已知限制\n")
    out.append(LIMITATIONS)
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--pred", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.metrics, encoding="utf-8") as fh:
        met = json.load(fh)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(render(met, args.pred))
    print(f"报告 → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
