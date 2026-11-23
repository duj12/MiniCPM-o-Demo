# VLM-Jev 八字段评测数据集落地执行计划

> **目标**：让 Agent 分阶段发现、申请、下载、整理并评测适用于 Social
> State / VLM-Jev
> 的公开数据集，优先覆盖真实人机对话，再补齐八个状态字段的专项能力。
>
> **执行原则**：先做小规模可运行验证，再扩展下载；先核实许可和标注，再下载大文件；不把"有相关视频"误认为"有可直接计算的
> Ground Truth"。

------------------------------------------------------------------------

## 0. 项目目标与最终交付物

### 0.1 评测目标

评估 VLM-Jev 输出的八个字段及其枚举选项是否准确：

1.  `ATTENTION`
2.  `ACTION`
3.  `EMOTION`
4.  `FEATURE`
5.  `BEHAVIOR`
6.  `RELATION`
7.  `ENV`
8.  `POSITION`

评测输入应尽量贴近实际运行链路：

-   `Frame`：单帧图像；
-   `Clip`：连续视频片段；
-   `Clip + ASR Context`：连续视频 + 当前 ASR
    话轮文本（如数据集提供同步音频/转写）。

**重要**：公开数据集未必使用与项目完全相同的字段定义和枚举值。Agent
必须先建立标签映射表；无法可靠映射的样本标记为
`unmappable`，不得强行计分。

### 0.2 最终交付目录

建议建立独立工作目录：

``` text
vlm_jev_eval/
├── README.md
├── plan/
│   ├── execution_plan.md
│   ├── dataset_register.csv
│   ├── field_label_mapping.yaml
│   └── license_review.md
├── datasets/
│   ├── raw/                 # 原始下载，只读
│   ├── processed/            # 统一格式
│   └── manifests/            # 文件清单、校验和、来源
├── annotations/
│   ├── source_labels/        # 原始标签
│   ├── mapped_labels/        # 映射到项目 Schema
│   └── manual_review/        # 人工复核样本
├── eval/
│   ├── adapters/             # 各数据集读取适配器
│   ├── predictions/          # VLM-Jev 输出
│   ├── metrics/              # 指标与混淆矩阵
│   └── reports/
└── logs/
```

### 0.3 Agent 必须交付的文件

-   `dataset_register.csv`：数据集、官方地址、下载状态、许可状态、数据量、字段覆盖、限制。
-   `license_review.md`：逐数据集许可核查结论，特别标明是否允许商用、模型评测、再分发。
-   `field_label_mapping.yaml`：原始标签到 VLM-Jev 八字段枚举的映射。
-   `manifest.jsonl`：每个样本的来源、文件路径、时长、分辨率、标注可用性、拆分信息。
-   `predictions.jsonl`：模型预测结果。
-   `metrics.json`：字段级指标、类别级指标、场景分组指标。
-   `report.md`：数据集覆盖情况、模型表现、错误案例和数据缺口。

------------------------------------------------------------------------

## 1. 优先级总览

按"与真实人机交互的接近程度 + 可用标注 + 可落地性"排序。先执行
P0，完成验收后再进入 P1、P2。

  -----------------------------------------------------------------------------------------------------------------------------------------
  优先级         数据集         主要用途                                        与人机对话相关性        预期动作
  -------------- -------------- ----------------------------------------------- ----------------------- -----------------------------------
  P0             SHREC / HSRI   真实人-社交机器人交互、社会属性和交互错误理解   极高                    先检查许可、申请访问、跑官方基线

  P0             MERCI-plus     真实机器人多轮对话、视觉情绪、跨模态情绪冲突    极高                    优先下载可访问的数据和小样本媒体

  P0             SocialBench    16 个数据集、30 项社会感知任务及评测代码        中（主要是专项感知）    克隆仓库，先跑通可获取子集

  P1             MuMMER         Pepper 机器人第一视角、多人与移动视角感知       极高                    核查下载入口和标注结构，申请/下载

  P1             HRI-SENSE      用户对机器人行为的动作、姿态、情绪反应          极高                    下载 Zenodo 数据，检查多模态文件

  P1             Seamless       大规模自然双人交互、动作和非语言行为            中（主要为人-人交互）   只取小样本/开发集，不下载全量
                 Interaction                                                                            

  P2             HR-ACT         人与机器人动作类别和交流意图                    高                      核实论文配套数据是否可获取

  P2             GazeFollow /   注视方向、注视目标、注意力                      低（非专门人机对话）    作为 ATTENTION 专项测试集
                 VAT                                                                                    

  P2             EMOTIC /       场景情绪、面部情绪                              低（非专门人机对话）    作为 EMOTION 专项测试集
                 Aff-Wild2                                                                              

  P2             PISC /         人际关系、空间距离                              低（非专门人机对话）    作为 RELATION / POSITION 专项测试集
                 Proxemics                                                                              
  -----------------------------------------------------------------------------------------------------------------------------------------

**排序说明**：P0 的核心是"真实人机交互"；SocialBench
虽然不是人机对话数据集，但其评测流水线和子集适合补足字段级指标。P1/P2
是扩展能力覆盖，不应替代 P0。

------------------------------------------------------------------------

## 2. P0 阶段：真实人机交互核心集 + 评测框架

### 2.1 SHREC / HSRI

-   官方代码仓库：<https://github.com/mitmedialab/SHREC>
-   相关仓库：<https://github.com/TIER-multi-robot/SHREC_VLM_HRI>
-   Hugging Face 子集：
    -   <https://huggingface.co/datasets/MIT-personal-robots/shrec_wellness_home>
    -   <https://huggingface.co/datasets/MIT-personal-robots/shrec_wellness_dorm>
    -   <https://huggingface.co/datasets/MIT-personal-robots/shrec_empathic>

**为什么优先**：这是实际人类与社交机器人交互的视频数据，包含多轮对话上下文、社会属性，以及
social error / competence、rationale、correction
等标注。适合检查模型是否理解真实交互中的社会行为，而不只是识别静态表情。

**Agent 执行步骤**

1.  `git clone https://github.com/mitmedialab/SHREC.git`
2.  阅读 README、数据卡、论文及下载说明。
3.  检查三个子集的访问要求、许可和使用限制。
4.  若 Hugging Face
    要求登录、同意条款或人工审批，停止自动绕过；记录需要用户完成的授权步骤。
5.  获得授权后，优先下载一个子集的小样本或最小可运行样本，不要一开始全量下载。
6.  运行仓库提供的数据预处理和评测脚本，确认样本、视频帧、转写、标签能正确关联。
7.  记录原始七类社会属性与项目八字段之间的对应关系；不要假设两套 Schema
    一一对应。

**重点评估字段**

-   `ATTENTION`：只有存在明确注视/注意力标注时才计分；否则作为人工复核样本。
-   `ACTION`：交互动作、可观察行为。
-   `EMOTION`：仅在有明确情绪 Ground Truth 时计分。
-   `BEHAVIOR`：社会行为、交互行为。
-   `RELATION`：人-机器人交互关系及互动角色。
-   `ENV`：家庭、宿舍等环境类别（需核对标签定义）。
-   `FEATURE`、`POSITION`：预计需要补标或与其他数据集联合评测。

**验收标准**

-   成功读取至少一个授权子集；
-   生成带视频帧路径、对话上下文、原始标签的 manifest；
-   跑通至少一个官方任务；
-   输出字段映射表和不可映射字段清单；
-   记录许可状态。当前仓库标示许可仍待最终批准时，不得默认可商用或可再分发。

### 2.2 MERCI-plus

-   Hugging
    Face：<https://huggingface.co/datasets/zhijin-meng/MERCI-plus>
-   数据集卡中提供原始 MERCI
    数据集及使用说明入口；以数据卡当前版本为准。

**为什么优先**：这是与真实社交机器人 ARI
交互的开放域对话数据，包含同步视频（多视角）、音频、转写，以及用户视觉情绪、文本情感和融合情感信息。尤其适合测试"用户说的话"和"用户脸上的状态"不一致时，VLM-Jev
是否能正确依据视觉证据判断。

**Agent 执行步骤**

1.  使用 Hugging Face 数据集页面核查最新版本、许可、文件结构和数据卡。
2.  先下载结构化 turn-level 数据和 manifest；再按需下载一个 session
    的音视频。
3.  检查每条 turn 的时间戳能否与视频/音频片段对齐。
4.  单独抽取用户 turn，不要把机器人自己的发言当作用户状态标签。
5.  将
    `emotion_visual`、`sentiment`、`affect_fused`、`cross_modal_valence_conflict`
    等原始字段保留，不要覆盖。
6.  优先构造三组测试：
    -   视觉情绪分类；
    -   视觉情绪与文本情感一致；
    -   视觉情绪与文本情感冲突。
7.  对模型输入分别运行 `Clip` 和 `Clip + ASR Context`，比较 ASR
    文本是否导致视觉判断偏移。

**重点评估字段**

-   `EMOTION`：主评测字段。
-   `BEHAVIOR`：对话中的可观察非语言行为，若无直接标签则只做人工复核。
-   `ATTENTION`：从视频提取后人工标注的小子集。
-   `RELATION`：用户与机器人角色关系可用于基础关系类别，但需核对项目定义。
-   其他字段不应因数据集中存在视频就默认可评测。

**验收标准**

-   成功加载 turn-level 数据；
-   成功关联至少一个 session 的视频和时间戳；
-   输出视觉情绪分类报告；
-   输出跨模态冲突子集报告；
-   生成至少 50 条人工抽检样本，检查数据对齐和标签可靠性。

### 2.3 SocialBench

-   官方仓库：<https://github.com/AtwMaxime/SocialBench>

**定位**：不是专门的人机对话数据集，而是社会场景理解的多任务评测框架。仓库覆盖
16 个数据集、30
项任务，并提供数据处理、模型评测和指标计算代码。它是八字段专项测评的基础工具，不应将其整体结果直接等同于
VLM-Jev 的人机交互能力。

**Agent 执行步骤**

1.  克隆仓库并阅读 README、环境配置、数据许可和各子集下载说明。
2.  不要一次性下载全部 16 个数据集。
3.  先运行仓库提供的环境检查和一个最小样本任务。
4.  优先选择以下子集：
    -   GazeFollow、VideoAttentionTarget（VAT）、VideoCoAttention：`ATTENTION`
    -   Aff-Wild2、MMEW、EMOTIC：`EMOTION`
    -   Proxemics：`POSITION` / `RELATION`
    -   PISC：`RELATION`
    -   MELD：对话情绪和多方交互上下文
    -   VoxConverse：说话人数量/多说话人场景辅助评估
5.  先确认每个数据集的许可、下载方式、标签定义和是否包含视频，而非只有图像或音频。
6.  使用其数据预处理/评测代码作为参考；为 VLM-Jev 写统一 adapter，不要求
    VLM-Jev 必须采用仓库原模型接口。

**验收标准**

-   至少跑通一个注视任务和一个情绪/关系任务；
-   导出每个子集的标签定义、样本数和许可状态；
-   输出 VLM-Jev 可复用的 adapter 接口；
-   不可访问或需要额外审批的子集写入阻塞清单。

------------------------------------------------------------------------

## 3. P1 阶段：机器人视角、身体行为和大规模交互

### 3.1 MuMMER

**用途**：Pepper
社交机器人的第一视角多模态交互，尤其适合移动设备和人形机器人摄像头视角的参考测试。

官方入口需要 Agent
在论文/项目页核实后登记。不要从非官方网盘或不明镜像下载。检索关键词：`MuMMER Multimodal Multi-party Human Robot Interaction dataset Pepper`.

**执行步骤**

1.  找到论文、官方项目页、数据下载页和许可。
2.  核查是否有 RGB、Depth、音频、人物跟踪/身份标注及交互任务标签。
3.  先获取可公开访问的样例或申请数据访问。
4.  检查相机运动、视角变化、多人出现/离开、遮挡等样本比例。
5.  将可用标签映射到 `POSITION`、`ATTENTION`、`RELATION`、`BEHAVIOR`。
6.  不存在 Ground Truth 的字段只做定性分析或人工补标。

**验收标准**：至少形成一个机器人第一视角测试子集，并按单人/多人、静止/移动、遮挡/无遮挡分组。

### 3.2 HRI-SENSE

-   Zenodo：<https://zenodo.org/records/14267885>

**用途**：真实用户与 TIAGo
机器人协作任务中的行为和情绪反应。数据说明包含面部关键点、面部动作单元、头部姿态、身体姿态、深度视频、对话转写、机器人关节运动、交互事件标签和问卷信息。

**执行步骤**

1.  下载 Zenodo 元数据和许可信息，确认文件清单、总大小和版本。
2.  先下载元数据/小文件，再下载必要的视频与传感器文件。
3.  解析时间戳，确认视频、姿态、对话、机器人动作和事件标签对齐。
4.  以用户为主体，避免将机器人动作误记为用户 `ACTION`。
5.  将问卷自评情绪与视频可观察情绪分开保存；自评不是逐帧视觉 Ground
    Truth。
6.  优先构建 `ACTION`、`BEHAVIOR`、`EMOTION`、`ATTENTION`
    的小规模测试集。

**验收标准**：输出至少一个同步样本；给出各模态时间偏差；明确哪些标签是用户自评、哪些是观察标注。

### 3.3 Seamless Interaction Dataset

-   官方项目页：<https://ai.meta.com/research/seamless-interaction/>
-   GitHub：<https://github.com/facebookresearch/seamless_interaction>
-   Hugging Face：从官方 GitHub / 项目页链接进入，核实当前数据集仓库。

**用途**：大规模双人面对面互动，包含自然对话、身体动作、面部行为和情绪相关标注。它主要是人-人互动，不是真实机器人对话；用于学习和测试一般社会行为能力，不可替代人机交互测试。

**执行步骤**

1.  克隆官方仓库，检查数据许可、下载工具和数据卡。
2.  只下载一个样本或小型 dev 样本，验证数据管线。
3.  不下载全量数据；官方完整数据规模约 27TB。
4.  先检查 `movement` / annotation
    文件的实际字段和版本，确认当前批次是否包含所需标注。
5.  重点抽取可映射到 `ACTION`、`BEHAVIOR`、`EMOTION`、`ATTENTION`
    的标注。
6.  对每个标签保留原始定义、时间粒度和置信度/来源信息。
7.  如果只有动作生成相关特征而没有可直接对应的 Ground
    Truth，不得把模型生成标签当作人工真值。

**验收标准**：下载并解析一个小样本；完成标签字典；确认样本是否适合做独立测试，而非只适合训练或开发。

------------------------------------------------------------------------

## 4. P2 阶段：八字段专项数据集

### 4.1 ACTION：HR-ACT

-   目标：补充人和 Pepper 机器人动作类别、交流性/非交流性动作识别。
-   执行：查找论文和
    OSF/官方数据入口；确认视频、动作类别、标注者评价和许可。
-   若原始视频无法获取，仅有论文描述，则登记为"不可执行"，不要自行复刻为公开数据。
-   不把人类主观交流意图评价与客观动作类别混为同一标签。

### 4.2 ATTENTION：GazeFollow、VideoAttentionTarget、VideoCoAttention

-   SocialBench 仓库：<https://github.com/AtwMaxime/SocialBench>
-   目标：注视方向、注视目标、共同注意力。
-   先使用 SocialBench
    的下载/预处理脚本；若官方源不可用，再访问原始论文链接寻找官方入口。
-   分开评估：
    -   gaze direction；
    -   gaze target；
    -   looking at device / robot（若标签支持）；
    -   joint attention（多人共同注意）。
-   不要把"眼睛朝向摄像头"直接等同于"正在关注 AI"。

### 4.3 EMOTION：EMOTIC、Aff-Wild2、MMEW

-   SocialBench 仓库：<https://github.com/AtwMaxime/SocialBench>
-   目标：场景情绪、面部表情、微表情/面部动作。
-   分开保存离散情绪、效价（valence）、唤醒度（arousal）、AU/微表情标签。
-   先确认数据集标签体系与 VLM-Jev 的 EMOTION 枚举是否一致。
-   对主观性较强的情绪类别报告 Macro-F1、混淆矩阵和人工复核结果。

### 4.4 RELATION / POSITION：PISC、Proxemics

-   SocialBench 仓库：<https://github.com/AtwMaxime/SocialBench>
-   目标：人物社会关系、人与人空间距离/近体空间。
-   PISC 的社会关系标签不等同于"用户与 AI
    的关系"，只能作为人与人关系的专项能力参考。
-   Proxemics
    的距离类别不一定等同于终端坐标系中的人物位置；必须定义坐标参考系、距离区间和摄像头视角。
-   对 `POSITION` 建议额外建立终端相机坐标系下的标注规范。

------------------------------------------------------------------------

## 5. 八字段标签映射与评测规则

### 5.1 建立映射文件

Agent 必须先读取项目现有 Social State
Schema，不能自行创造八字段枚举。将映射保存为
`field_label_mapping.yaml`，结构示例：

``` yaml
schema_version: "填写项目实际版本"
fields:
  ATTENTION:
    project_options: []
    source_datasets:
      - dataset: "GazeFollow"
        source_labels: []
        mapping:
          # 原始标签: 项目枚举
        unmappable_labels: []
  EMOTION:
    project_options: []
    source_datasets:
      - dataset: "MERCI-plus"
        source_labels: []
        mapping: {}
        unmappable_labels: []
```

对每个映射记录： - 项目枚举定义； - 数据集原始标签及定义； -
映射规则； - 是否一对一； - 是否需要人工复核； - 是否可计入正式分数。

### 5.2 统一样本格式

建议每条样本一行 JSONL：

``` json
{
  "sample_id": "dataset_split_original_id",
  "dataset": "dataset_name",
  "split": "test",
  "media": {
    "video": "relative/path/video.mp4",
    "frames": [],
    "audio": "relative/path/audio.wav"
  },
  "time": {
    "start_sec": 0.0,
    "end_sec": 8.0,
    "asr_turn_start_sec": null,
    "asr_turn_end_sec": null
  },
  "context": {
    "transcript": null,
    "speaker_role": null
  },
  "ground_truth": {
    "ATTENTION": null,
    "ACTION": null,
    "EMOTION": null,
    "FEATURE": null,
    "BEHAVIOR": null,
    "RELATION": null,
    "ENV": null,
    "POSITION": null
  },
  "label_metadata": {
    "source_label": {},
    "mapping_status": {},
    "annotation_source": "dataset_original_or_manual",
    "confidence": {},
    "review_status": "pending"
  },
  "license": {
    "dataset_license": "record_exact_license",
    "commercial_use": "unknown"
  }
}
```

缺失标签使用 `null`，不能填成 `neutral`、`none`
或其他默认类别。`unknown` 只有在项目 Schema
明确包含该枚举时才作为模型标签；否则它是评测缺失状态，不参与分类准确率。

### 5.3 输入窗口设计

对有视频和时间戳的数据，建立三个可比较输入模式：

  模式         输入内容              目的
  ------------ --------------------- ------------------
  Frame        代表帧/多帧           静态视觉感知
  Clip         连续短视频            动态行为理解
  Clip + ASR   视频 + 当前话轮转写   真实部署链路评测

必须记录采样帧率、最大帧数、视频长度、分辨率和 ASR
上下文范围，确保同一模型版本的实验可复现。

### 5.4 指标

每个字段单独报告：

-   Accuracy；
-   Macro-F1；
-   Weighted-F1；
-   每个枚举类别的 Precision / Recall / F1；
-   Confusion Matrix；
-   有效标签覆盖率（可映射且可评分样本数 / 总样本数）。

多标签字段另报
Micro-F1、Macro-F1。连续值字段（如距离、坐标、效价/唤醒度）另用 MAE /
RMSE 或区间准确率，不能硬转成普通分类准确率。

总体分数不得掩盖字段差异。必须同时报告： 1. 八字段分别的分数； 2.
每个字段的类别分数； 3. 各数据集分数； 4.
各终端/视角/人数/距离分组分数； 5. 不可映射标签比例。

### 5.5 防止数据泄漏

-   按 session / participant / recording 划分，不按相邻视频帧随机切分。
-   同一个人的同一段交互不得同时进入开发集和测试集。
-   原始数据集官方 test split 优先保留。
-   若无官方 split，建立固定的 group split 并保存 ID 清单。
-   用于提示词调优或模型微调的数据，不得再作为最终测试集。
-   测试集版本冻结，任何变更都记录版本号和原因。

------------------------------------------------------------------------

## 6. Agent 分阶段执行流程与停止条件

### Phase 0：项目 Schema 与环境盘点

**任务**

1.  在项目仓库中找到 Social State Schema、八字段定义和枚举表。
2.  找到 VLM-Jev 当前输入/输出 JSON Schema、模型调用脚本和推理环境。
3.  建立目录结构和 `dataset_register.csv`。
4.  检查磁盘空间、网络、Hugging Face 登录状态、Git LFS / `hf` CLI。
5.  记录当前可用 GPU/CPU；数据下载与预处理不要默认占用推理 GPU。

**交付**：Schema 摘要、环境报告、数据集登记表空模板。

**停止条件**：如果找不到正式 Schema，先向用户报告并请求 Schema
文件；不得自行假定八字段选项。

### Phase 1：P0 数据集可用性验证

按 SHREC → MERCI-plus → SocialBench 顺序执行。

每个数据集必须完成： 1. 官方来源核验； 2. 许可核验； 3. 下载权限核验；
4. 小样本下载； 5. 数据结构解析； 6. 标签和媒体对齐； 7. 字段映射初稿；
8. 生成样本 manifest； 9. 运行最小评测。

**停止条件**：遇到登录/审批/许可限制时停止下载，输出需要用户操作的事项，不尝试绕过访问控制。

### Phase 2：P1 机器人视角与行为扩展

按 MuMMER → HRI-SENSE → Seamless Interaction 执行。

**停止条件**：若下载成本巨大，先用 1--10
个样本验证处理链路，再由用户确认是否扩大规模。Seamless Interaction
不得默认全量下载。

### Phase 3：P2 字段专项补齐

按字段缺口选择 GazeFollow/VAT、EMOTIC/Aff-Wild2、PISC/Proxemics、HR-ACT
等。

**停止条件**：只有在确认标签定义、许可、媒体和 Ground Truth
可用后，才纳入正式计分集。

### Phase 4：统一 VLM-Jev 评测

1.  实现统一 dataset adapter。
2.  将样本转换为统一 JSONL。
3.  使用固定模型版本、固定提示词、固定采帧策略运行推理。
4.  保存原始模型输出，不要只保存解析后的枚举。
5.  对齐 Ground Truth，计算指标和混淆矩阵。
6.  抽取错误案例，按字段、类别、场景归因。
7.  输出 `report.md` 和 `metrics.json`。

### Phase 5：自建终端补充集

针对四类终端分别设计采集矩阵：

  终端           优先补齐的难点
  -------------- -------------------------------------------------
  立式大屏       用户距离、注视屏幕/摄像头、站立姿态、多人围观
  AGV 移动小屏   相机运动、用户靠近/离开、视角变化、遮挡、多用户
  桌面小屏       坐姿、近距离脸部、视线偏移、长时间聆听/走神
  人形机器人     全身动作、面对面距离、多人交互、头部/身体朝向

每段视频至少标注： - 终端类型和相机位置； - 参与人数及人物 ID（使用匿名
ID）； - 时间区间； - 八字段可观察标签； - 标签来源和标注者； -
不确定/不可观察原因。

建议双人独立标注一部分样本，计算 Cohen's Kappa（适用分类）或
ICC（适用连续值），分歧样本仲裁后再进入正式测试集。

------------------------------------------------------------------------

## 7. 数据下载与工程约束

1.  **先小样本，后批量**：每个新数据集先下载 1--10
    个样本，验证媒体、标注、时间戳和解析代码。
2.  **保留原始文件**：`datasets/raw/` 只读；预处理写入 `processed/`。
3.  **可恢复下载**：使用官方
    CLI/API，记录命令、版本、时间和失败原因；支持断点续传。
4.  **校验完整性**：保存文件大小、SHA256（若可计算）和下载来源。
5.  **不擅自再分发**：不得把受限数据上传到公共仓库、云盘或其他服务。
6.  **隐私保护**：视频可能包含可识别人物；限制访问，不做人脸身份识别，不尝试推断敏感属性。
7.  **许可优先**：数据可下载不代表可商用；不确定时标记
    `unknown`，暂停商用用途。
8.  **避免无效下载**：全量下载前估算总大小、剩余磁盘、解压空间和处理耗时。
9.  **数据集版本固定**：记录 Hugging Face revision/commit、Zenodo
    version、Git commit。
10. **禁止静默跳过**：下载失败、样本缺媒体、标签缺失、映射失败均写入日志和报告。

------------------------------------------------------------------------

## 8. 第一轮完成的定义（Definition of Done）

第一轮不要求下载所有数据集。完成以下内容即可进入模型优化：

-   [ ] 找到并确认项目八字段 Schema 和全部枚举。
-   [ ] SHREC
    完成访问/许可核验，并成功读取一个授权样本子集；如受限，形成明确阻塞报告。
-   [ ] MERCI-plus 成功加载 turn-level 标签，并完成至少一个 session
    的媒体对齐。
-   [ ] SocialBench 仓库环境跑通，至少完成一个 ATTENTION 或 EMOTION
    专项任务。
-   [ ] 建立
    `field_label_mapping.yaml`，标明可直接评测、需人工补标、不可映射三类。
-   [ ] 生成统一 `manifest.jsonl`。
-   [ ] VLM-Jev 至少跑通一个数据集的端到端评测。
-   [ ] 输出八字段初步覆盖率、可评分样本数、字段指标和错误案例。
-   [ ]
    形成下一阶段下载清单，明确数据量、许可、算力/存储成本和预期收益。

------------------------------------------------------------------------

## 9. Agent 最终汇报格式

每完成一个阶段，按以下格式汇报，不要只说"下载成功"：

``` text
阶段：
数据集：
官方来源：
版本 / Commit：
许可状态：
下载状态：
下载大小：
样本数：
视频 / 音频 / 转写是否齐全：
标注字段：
可映射到 VLM-Jev 的字段：
不可映射字段：
时间戳对齐情况：
已运行的评测任务：
输出文件路径：
遇到的问题：
需要用户决策的事项：
下一步建议：
```

最终报告必须明确回答：

1.  哪些公开数据集最适合真实人机对话？
2.  八个字段各自有多少条真正可评分的 Ground Truth？
3.  哪些字段只能靠人工补标？
4.  哪些数据集受许可/审批限制，不能直接用于商业产品？
5.  当前 VLM-Jev 最差的字段和最容易混淆的枚举是什么？
6.  下一轮应该优先补采哪种终端、哪种视角和哪类交互场景？

------------------------------------------------------------------------

## 10. 官方入口汇总

  ---------------------------------------------------------------------------------------------------------------
  数据集                              官方入口
  ----------------------------------- ---------------------------------------------------------------------------
  SHREC                               <https://github.com/mitmedialab/SHREC>

  SHREC Wellness Home                 <https://huggingface.co/datasets/MIT-personal-robots/shrec_wellness_home>

  SHREC Wellness Dorm                 <https://huggingface.co/datasets/MIT-personal-robots/shrec_wellness_dorm>

  SHREC Empathic                      <https://huggingface.co/datasets/MIT-personal-robots/shrec_empathic>

  MERCI-plus                          <https://huggingface.co/datasets/zhijin-meng/MERCI-plus>

  SocialBench                         <https://github.com/AtwMaxime/SocialBench>

  HRI-SENSE                           <https://zenodo.org/records/14267885>

  Seamless Interaction                <https://github.com/facebookresearch/seamless_interaction>

  Seamless Interaction 项目页         <https://ai.meta.com/research/seamless-interaction/>
  ---------------------------------------------------------------------------------------------------------------

> **执行优先级总结：先完成 SHREC、MERCI-plus、SocialBench 的 P0
> 小样本闭环；再扩展
> MuMMER、HRI-SENSE；最后按字段缺口补专项数据。不要一开始就全量下载，也不要把缺少
> Ground Truth 的视频计入准确率。**
