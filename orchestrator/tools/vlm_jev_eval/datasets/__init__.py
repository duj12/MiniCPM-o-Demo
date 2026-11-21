"""数据集适配层：每个数据集只产出它能给出真值的那些槽位。

统一产出 ``Sample``：两臂看到**完全相同的帧**，GT 带质量标记
（``exact`` 精确标注 / ``auto`` 几何或像素派生 / ``manual`` 人工）。

    for s in iter_samples("coco", root, limit=500):
        s.frames  # [jpeg 路径]
        s.gt      # {"POSITION.region": "center", ...}
        s.quality # {"POSITION.region": "exact", ...}
"""
from __future__ import annotations

import os
import tarfile
import zipfile
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

import numpy as np


@dataclass
class Sample:
    sample_id: str
    dataset: str
    frames: List[str]
    gt: Dict[str, Any]
    quality: Dict[str, str] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    #: 可选音频段（MERCI 有；静止图像数据集为 None）
    audio: Optional[str] = None

    def row(self) -> Dict[str, Any]:
        return {"sample_id": self.sample_id, "dataset": self.dataset,
                "frames": self.frames, "gt": self.gt,
                "quality": self.quality, "meta": self.meta}


# --------------------------------------------------------------------------- #
#  几何 / 像素派生
# --------------------------------------------------------------------------- #

def region_from_box(x1: float, y1: float, x2: float, y2: float,
                    w: float, h: float) -> str:
    """bbox 中心 → 九宫格。``(x1,y1,x2,y2)`` 与画幅 ``(w,h)``。"""
    cx = (x1 + x2) / 2.0 / max(w, 1e-6)
    cy = (y1 + y2) / 2.0 / max(h, 1e-6)
    col = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "center")
    row = "top" if cy < 1 / 3 else ("bottom" if cy > 2 / 3 else "middle")
    if row == "middle":
        return {"left": "middle_left", "center": "center",
                "right": "middle_right"}[col]
    return {"top": {"left": "top_left", "center": "top_center",
                    "right": "top_right"},
            "bottom": {"left": "bottom_left", "center": "bottom_center",
                       "right": "bottom_right"}}[row][col]


def mean_luma(path: str) -> Optional[float]:
    """图片平均亮度（0~255，BT.601）。失败返回 None。"""
    try:
        import cv2
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return None
        small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
        b, g, r = small[:, :, 0], small[:, :, 1], small[:, :, 2]
        return float((0.299 * r + 0.587 * g + 0.114 * b).mean())
    except Exception:  # noqa: BLE001
        return None


def lighting_from_luma(luma: Optional[float]) -> Optional[str]:
    """亮度 → ``ENV.lighting`` 三档（自动 GT，非人工）。

    阈值取 60 / 170：室内正常照明一般在 90~150；<60 基本是弱光；
    >170 是窗外直射或大面积高光。``backlit`` 判不出来，本槽位不覆盖。
    """
    if luma is None:
        return None
    if luma < 60:
        return "dim"
    if luma > 170:
        return "bright"
    return "normal"


def posture_from_joints(joints: Dict[str, Any]) -> Optional[str]:
    """关节点 → ``BEHAVIOR.posture`` 三档（standing / sitting / lying）。

    ``joints`` 是 ``{名字: (x, y, 可见)}``（COCO 17 或 MPII 16 关节均可，
    按名字取）。判据：

    * 肩、髋各取**左右中点**再连成躯干 —— 混用一侧肩和另一侧髋会把躯干
      算短（实测 MPII 视频帧里坐姿因此被误判成站立）；
    * **躺**：躯干接近水平（|dx| > 1.5|dy|）；
    * **站**：踝中点到髋中点的竖直距离 ≥ 躯干的 1.55 倍（成人腿约占身高
      一半、躯干约三成，比值 ~1.6~1.8）；
    * **坐**：比值落在 0.15~1.55 之间；
    * 证据不足（髋或肩不可见、没有踝）→ ``None``（不评，不硬猜）。

    ``squatting`` / ``bending`` 不在本判据的输出里：几何上分不开，不硬猜。

    这是**自动派生 GT**，本身有误差；报告里用它当该槽位的质量上限。
    """
    def ok(name: str) -> bool:
        j = joints.get(name)
        return bool(j) and float(j[2]) > 0

    def mid(*names: str):
        pts = [(float(joints[n][0]), float(joints[n][1]))
               for n in names if ok(n)]
        if not pts:
            return None
        return (sum(p[0] for p in pts) / len(pts),
                sum(p[1] for p in pts) / len(pts))

    sho = mid("left_shoulder", "right_shoulder")
    hip = mid("left_hip", "right_hip")
    ank = mid("left_ankle", "right_ankle")
    if sho is None or hip is None:
        return None

    dx, dy = abs(hip[0] - sho[0]), abs(hip[1] - sho[1])
    torso = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    if dx > 1.5 * dy:
        return "lying"
    if ank is None:
        return None

    leg = ank[1] - hip[1]
    if leg <= 0:
        return None
    ratio = leg / torso
    if ratio >= 1.55:
        return "standing"
    if ratio >= 0.15:
        return "sitting"
    return None


# --------------------------------------------------------------------------- #
#  下载物解包
# --------------------------------------------------------------------------- #

def ensure_extracted(archive: str, marker: str) -> None:
    """``archive`` 解到同目录（幂等，``marker`` 存在就跳过）。"""
    root = os.path.dirname(archive)
    if os.path.exists(os.path.join(root, marker)):
        return
    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(root)
    elif archive.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive) as tf:
            tf.extractall(root)
    else:
        raise ValueError(f"不认识的归档: {archive}")
    open(os.path.join(root, marker), "w").close()


def require(path: str, hint: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"缺少 {path}；先跑 fetch_datasets.sh（{hint}）")
    return path


# --------------------------------------------------------------------------- #
#  注册表
# --------------------------------------------------------------------------- #

DATASETS = ("coco", "ade20k", "wider", "mpii", "merci", "manual")


def iter_samples(name: str, root: str, limit: int = 0, seed: int = 0,
                 **kw: Any) -> Iterator[Sample]:
    """统一入口。``limit=0`` 表示该数据集默认抽样量。"""
    if name == "coco":
        from . import coco
        return coco.iter_samples(root, limit or 500, seed)
    if name == "ade20k":
        from . import ade20k
        return ade20k.iter_samples(root, limit or 400, seed)
    if name == "wider":
        from . import widerface
        return widerface.iter_samples(root, limit or 400, seed)
    if name == "mpii":
        from . import mpii
        return mpii.iter_samples(root, limit or 600, seed)
    if name == "merci":
        from . import merci
        return merci.iter_samples(root, limit or 1205, seed, **kw)
    if name == "manual":
        from . import manual
        return manual.iter_samples(root, limit or 0, seed)
    raise ValueError(f"未知数据集 {name}；可选 {DATASETS}")


__all__ = [
    "Sample", "DATASETS", "iter_samples", "region_from_box", "mean_luma",
    "lighting_from_luma", "posture_from_joints", "ensure_extracted", "require",
]
