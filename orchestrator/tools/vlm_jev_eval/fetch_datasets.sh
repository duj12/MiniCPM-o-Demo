#!/usr/bin/env bash
# 下载八字段测评用的多数据集套件（全部无需申请）。
#
#   ROOT=/data/megastore/Projects/DuJing/vlm_jev_data \
#     bash orchestrator/tools/vlm_jev_eval/fetch_datasets.sh
#
# 实测可达性（2026-11-21，本地 Windows 与 106 双向）：
#   images.cocodataset.org / data.csail.mit.edu / ai2-public-datasets.s3 /
#   datasets.d2.mpi-inf.mpg.de 直连 200；WIDER 与 MERCI 走 hf-mirror。
#   Google Drive / image-net.org / zenodo(106) 不可用 —— 已排除。
set -euo pipefail

ROOT="${ROOT:-/data/megastore/Projects/DuJing/vlm_jev_data}"
PYBIN="${PYBIN:-/home/dujing/miniconda3/envs/py310/bin}"
HF="${HF:-$PYBIN/hf}"
[ -x "$HF" ] || HF="$PYBIN/huggingface-cli"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"

mkdir -p "$ROOT"/{merci_plus,coco_val2017,ade20k,wider_face,mpii_human_pose,shrec,socialbench}
cd "$ROOT"

dl() {  # dl <url> <out>
  echo "[dl] $2"
  curl -fL -C - --retry 5 --retry-delay 3 --retry-all-errors \
       --connect-timeout 20 -o "$2" "$1"
}

hfd() {  # hfd <repo> <local-dir>
  echo "[hf] $1 -> $2"
  "$HF" download "$1" --repo-type dataset --local-dir "$2" --max-workers 8
}

# ---- COCO val2017（1.06 GB）------------------------------------------------
dl http://images.cocodataset.org/zips/val2017.zip \
   coco_val2017/val2017.zip
dl http://images.cocodataset.org/annotations/annotations_trainval2017.zip \
   coco_val2017/annotations_trainval2017.zip

# ---- ADE20K 2016（0.97 GB）-------------------------------------------------
dl http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip \
   ade20k/ADEChallengeData2016.zip

# ---- MPII Human Pose（12.1 GB 图 + 12 MB 标注）-----------------------------
dl https://datasets.d2.mpi-inf.mpg.de/andriluka14cvpr/mpii_human_pose_v1_u12_2.zip \
   mpii_human_pose/annotations.zip
dl https://datasets.d2.mpi-inf.mpg.de/andriluka14cvpr/mpii_human_pose_v1.tar.gz \
   mpii_human_pose/images.tar.gz

# ---- WIDER FACE val（0.37 GB + 3.6 MB 标注，hf-mirror）--------------------
hfd CUHK-CSE/wider_face wider_face/full

# ---- MERCI-plus（约 14.5 GB）-----------------------------------------------
hfd zhijin-meng/MERCI-plus merci_plus

# ---- 只 clone 代码仓的（数据集本身需申请/网盘）-----------------------------
clone() {  # clone <url> <dir>
  [ -d "$2/.git" ] && { echo "[git] $2 已存在"; return; }
  git clone --depth 1 "$1" "$2" || echo "[git] $2 clone 失败（不阻断）"
}
clone https://github.com/mitmedialab/SHREC.git shrec/SHREC
clone https://github.com/TIER-multi-robot/SHREC_VLM_HRI.git shrec/SHREC_VLM_HRI
clone https://github.com/AtwMaxime/SocialBench.git socialbench/SocialBench

cat > shrec/DATA_BLOCKED.md <<'MD'
# SHREC 数据未下载

HF 上的三个 SHREC 子集全部 `gated: manual`，申请截止 2026-11-21 仍在 pending。
**未绕过访问控制**，只 clone 了代码仓。

| 子集 | 状态 |
|---|---|
| SHREC (mitmedialab) | gated，pending |
| SHREC_VLM_HRI | gated，pending |

拿到 access token 后：
`HF_ENDPOINT=https://hf-mirror.com hf download <repo> --repo-type dataset --local-dir <dir>`
MD

cat > socialbench/SUBSET_BLOCKED.md <<'MD'
# SocialBench 只 clone 了代码

SocialBench 的 16 个子数据集（GazeFollow / VAT / PISC / Proxemics / EMOTIC /
MELD / …）各自另有下载入口，多数在 Google Drive 或表单申请，本次均未下载。

已实测不可达：Google Drive（本地与 106 都是 000）、image-net.org（000）。
MD

ls -lh coco_val2017 ade20k mpii_human_pose wider_face/full data 2>/dev/null || true
echo
echo "== 大小校验（期望值来自 2026-11-21 的 HEAD Content-Length）=="
python3 - <<'PY' || true
import os
want = {
 "coco_val2017/val2017.zip": 815585330,
 "coco_val2017/annotations_trainval2017.zip": 241778818,
 "ade20k/ADEChallengeData2016.zip": 967382037,
 "mpii_human_pose/annotations.zip": 12340483,
 "mpii_human_pose/images.tar.gz": 12088943206,
 "wider_face/full/data/WIDER_val.zip": 362752168,
 "wider_face/full/data/wider_face_split.zip": 3591642,
}
root = os.environ.get("ROOT", ".")
for rel, exp in want.items():
    p = os.path.join(root, rel)
    got = os.path.getsize(p) if os.path.exists(p) else -1
    print(("OK  " if got == exp else "DIFF"), rel, got, "expected", exp)
PY

cat > P0_README.md <<'MD'
# OmniData/Test —— 八字段测评数据集

| 数据集 | 大小 | 用途（槽位） | 许可/入口 |
|---|---|---|---|
| MERCI-plus | ~14.5 GB | EMOTION.visual | apache-2.0，HF `zhijin-meng/MERCI-plus` |
| COCO val2017 | 1.06 GB | POSITION.region / RELATION.person_count / ENV.objects / BEHAVIOR.posture | CC BY 4.0（COCO 条款）|
| ADE20K 2016 | 0.97 GB | ENV.objects | MIT/学术使用 |
| MPII Human Pose | 12.1 GB | RELATION.person_count / BEHAVIOR.posture / BEHAVIOR.activity | 学术使用 |
| WIDER FACE val | 0.37 GB | ATTENTION.orientation / ENV.lighting | 学术使用 |
| 人工抽检 | 60 帧 | ATTENTION.gaze / ENV.scene / ACTION.type 等 | 本项目标注 |
| SHREC / SocialBench | 代码 | — | gated，见各自 *_BLOCKED.md |

评测代码与产物：`vlm_jev_eval/`。
MD

echo
echo "完成：$ROOT"
