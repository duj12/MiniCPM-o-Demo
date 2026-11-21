"""按 (臂, 数据集, 槽位) 算指标。纯 Python，不依赖 sklearn。

三类槽位：

* **分类**（绝大多数）：accuracy / macro-F1 / weighted-F1 / per-class P/R/F1 /
  混淆矩阵。``unknown`` 是一个普通类别（计错但单列）；``PRED_MISSING``
  （模型没给结论）**不计入准确率分母**，只反映在 ``coverage`` 里。
* **数值**（``RELATION.person_count``）：精确匹配率、MAE；另给 1/2/3/4+ 分桶准确率。
* **集合**（``ENV.objects``）：逐物体 binary P/R/F1 + micro-F1。

``UNMAPPABLE`` 的 GT（如 MERCI 的 disgust）整体不计分，只报预测分布。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence, Tuple

from .mapping import (NUMERIC_SLOTS, PRED_MISSING, SET_SLOTS, SLOT_ENUMS,
                      UNMAPPABLE)

COUNT_BUCKETS = ("1", "2", "3", "4+")


def _bucket(n: int) -> str:
    return "4+" if n >= 4 else str(n)


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def classification(y_true: List[str], y_pred: List[str],
                   labels: Sequence[str]) -> Dict[str, Any]:
    """混淆矩阵 + 每类 P/R/F1 + macro/weighted F1 + accuracy。"""
    labels = list(labels)
    idx = {lab: i for i, lab in enumerate(labels)}
    n = len(labels)
    cm = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        cm[idx[t]][idx[p]] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []
    weighted = 0.0
    total = sum(sum(r) for r in cm)
    for i, lab in enumerate(labels):
        tp = cm[i][i]
        fp = sum(cm[j][i] for j in range(n)) - tp
        fn = sum(cm[i]) - tp
        p, r, f = _prf(tp, fp, fn)
        support = sum(cm[i])
        per_class[lab] = {"precision": round(p, 4), "recall": round(r, 4),
                          "f1": round(f, 4), "support": support}
        if support:
            f1s.append(f)
            weighted += f * support
    correct = sum(cm[i][i] for i in range(n))
    return {
        "labels": labels,
        "confusion": cm,
        "per_class": per_class,
        "accuracy": round(correct / total, 4) if total else None,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "weighted_f1": round(weighted / total, 4) if total else None,
        "n_scored": total,
    }


def _binary_gt(pred: Any, positive: str) -> str:
    return positive if pred == positive else f"not_{positive}"


def eval_slot(slot: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """单槽位。``rows`` 已按 (arm, dataset) 过滤。"""
    gt_rows = [r for r in rows if r.get("gt") not in (None, UNMAPPABLE)]
    unmappable = [r for r in rows if r.get("gt") == UNMAPPABLE]
    support = len(gt_rows)
    out: Dict[str, Any] = {
        "slot": slot, "support": support,
        "unmappable": len(unmappable),
        "gt_quality": _quality_hist(gt_rows),
    }
    if not gt_rows:
        out["kind"] = "none"
        return out

    if slot in NUMERIC_SLOTS:
        return _eval_numeric(out, gt_rows)
    if slot in SET_SLOTS:
        return _eval_set(out, gt_rows)

    binary_pos = next((r.get("binary_positive") for r in gt_rows
                       if r.get("binary_positive")), None)
    kept = [r for r in gt_rows if r["pred"] != PRED_MISSING]
    out["coverage"] = round(len(kept) / support, 4)
    out["n_predicted"] = len(kept)
    if binary_pos:
        yt = [_binary_gt(r["gt"], binary_pos) for r in kept]
        yp = [_binary_gt(r["pred"], binary_pos) for r in kept]
        labels = [binary_pos, f"not_{binary_pos}"]
    else:
        yt = [str(r["gt"]) for r in kept]
        yp = [str(r["pred"]) for r in kept]
        labels = list(SLOT_ENUMS.get(slot, ()))
    # 预测落在枚举外（如 WIDER 的粗二值 GT + 预测 unknown）也算一类
    for lab in yt + yp:
        if lab not in labels:
            labels.append(lab)
    res = classification(yt, yp, labels)
    res["kind"] = "categorical"
    out.update(res)
    out["unknown_rate"] = (round(sum(1 for p in yp if p == "unknown") / len(yp), 4)
                           if yp else None)
    # 不计分的那些样本，模型预测了什么
    out["unscored_pred_dist"] = _dist([r["pred"] for r in gt_rows
                                       if r["pred"] == PRED_MISSING])
    return out


def _quality_hist(rows: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    hist: Dict[str, int] = {}
    for r in rows:
        q = r.get("quality") or "unknown"
        hist[q] = hist.get(q, 0) + 1
    return hist


def _dist(vals: List[Any]) -> Dict[str, int]:
    d: Dict[str, int] = {}
    for v in vals:
        d[str(v)] = d.get(str(v), 0) + 1
    return d


def _eval_numeric(out: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pairs = [(int(r["gt"]), r["pred"]) for r in rows
             if isinstance(r["pred"], int)]
    out["kind"] = "numeric"
    out["coverage"] = round(len(pairs) / len(rows), 4) if rows else 0.0
    out["n_predicted"] = len(pairs)
    if not pairs:
        return out
    exact = sum(1 for g, p in pairs if g == p) / len(pairs)
    mae = sum(abs(g - p) for g, p in pairs) / len(pairs)
    buck = sum(1 for g, p in pairs if _bucket(g) == _bucket(p)) / len(pairs)
    out.update({
        "exact_match": round(exact, 4),
        "mae": round(mae, 4),
        "bucket_labels": list(COUNT_BUCKETS),
        "bucket_accuracy": round(buck, 4),
        "confusion": _count_confusion([_bucket(g) for g, _ in pairs],
                                      [_bucket(p) for _, p in pairs]),
    })
    for b in COUNT_BUCKETS:
        out.setdefault("per_bucket", {})[b] = {
            "support": sum(1 for g, _ in pairs if _bucket(g) == b),
            "correct": sum(1 for g, p in pairs if _bucket(g) == b
                           and _bucket(p) == b),
        }
    return out


def _count_confusion(yt: List[str], yp: List[str]) -> Dict[str, Dict[str, int]]:
    labels = list(COUNT_BUCKETS)
    for lab in yp:
        if lab not in labels:
            labels.append(lab)
    cm = {a: {b: 0 for b in labels} for a in labels}
    for t, p in zip(yt, yp):
        cm[t][p] += 1
    return cm


def _eval_set(out: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out["kind"] = "set"
    out["coverage"] = 1.0
    out["n_predicted"] = len(rows)
    per: Dict[str, Dict[str, float]] = {}
    tp = fp = fn = 0
    vocab = sorted({o for r in rows for o in (r["gt"] or [])}
                   | {o for r in rows for o in (r["pred"] or [])})
    for obj in vocab:
        a_tp = sum(1 for r in rows if obj in (r["gt"] or [])
                   and obj in (r["pred"] or []))
        a_fp = sum(1 for r in rows if obj not in (r["gt"] or [])
                   and obj in (r["pred"] or []))
        a_fn = sum(1 for r in rows if obj in (r["gt"] or [])
                   and obj not in (r["pred"] or []))
        p, rec, f = _prf(a_tp, a_fp, a_fn)
        per[obj] = {"precision": round(p, 4), "recall": round(rec, 4),
                    "f1": round(f, 4),
                    "support": sum(1 for r in rows if obj in (r["gt"] or []))}
        tp += a_tp
        fp += a_fp
        fn += a_fn
    p, r, f = _prf(tp, fp, fn)
    out.update({"per_object": per, "micro_precision": round(p, 4),
                "micro_recall": round(r, 4), "micro_f1": round(f, 4)})
    return out


def evaluate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """``[{arm, dataset, slot, gt, pred, quality, binary_positive?}]`` → 指标树。"""
    out: Dict[str, Any] = {}
    keys = sorted({(r["arm"], r["dataset"]) for r in rows})
    for arm, dataset in keys:
        sub = [r for r in rows if r["arm"] == arm and r["dataset"] == dataset]
        slots = sorted({r["slot"] for r in sub})
        for slot in slots:
            srows = [r for r in sub if r["slot"] == slot]
            out.setdefault(arm, {}).setdefault(dataset, {})[slot] = \
                eval_slot(slot, srows)
    return out


def delta_table(metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    """A → B 的差值（同数据集同槽位的 accuracy / macro-F1）。"""
    rows = []
    for dataset, slots in metrics.get("A", {}).items():
        for slot, a in slots.items():
            b = (metrics.get("B", {}).get(dataset, {}) or {}).get(slot)
            if not b:
                continue
            row = {"dataset": dataset, "slot": slot,
                   "kind": a.get("kind"),
                   "n_A": a.get("n_scored"), "n_B": b.get("n_scored")}
            for k in ("accuracy", "macro_f1", "weighted_f1", "micro_f1",
                      "exact_match", "mae", "coverage"):
                if a.get(k) is not None or b.get(k) is not None:
                    va, vb = a.get(k), b.get(k)
                    row[k] = {"A": va, "B": vb,
                              "delta": (round(vb - va, 4)
                                        if isinstance(va, (int, float))
                                        and isinstance(vb, (int, float)) else None)}
            rows.append(row)
    return rows


__all__ = ["evaluate", "eval_slot", "classification", "delta_table"]
