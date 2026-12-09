# OV25 视频理解 Benchmark 数据规格与质检设计文档

## 1. 数据集规模与配比

### 1.1 总体规模

统一筛选 **500 条高质量 3–10 分钟（`180s–600s`）独立视频**，总题量控制在 **~1,800 个任务点**（先从各源基准多捞 2~3 倍候选，再经盲测提纯留硬）：

| 赛道                          | 全量规模（500 视频）                | 负样本占比          | 核心来源基准（全 HF 零审批直拉）                                 |
|:--------------------------- |:---------------------------:|:--------------:|:-------------------------------------------------- |
| **Track 1：中长视频理解**          | ~600 题（170 视频）              | 10%（含前提错/拒答）   | LongVideoBench / MLVU                              |
| **Track 2：事件定位与 Grounding** | ~600 题（170 视频）              | 15%~20%（无事件拒答） | E.T. Bench / TimeLens-Bench / CG-Bench             |
| **Track 3：流式实时理解**          | ~300 会话 / ~600 交互点（160 视频）  | 20%（全程静默流）     | OVO-Bench / ProactiveVideoQA                       |
| **合计**                      | **~1,800 任务点 / 500 独立视频**   | **15%~20%**    | **7 个开源基准**                                        |

### 1.2 时长与分布约束

* **时长严格统一**：所有视频严格卡在 **`180s ~ 600s`（3–10 min）**，按 `3–5 min`（40%）、`5–8 min`（40%）、`8–10 min`（20%）分层抽样。
* **单视频密度上限**：同一条视频最多保留 5 个任务点，防止少数视频主导总分。
* **时间轴均匀性**：统计核心证据中心点在归一化时间 `[0.0, 1.0]` 五分位中的占比，单分位不超过 28%，避免扎堆片头/片尾。
* **训练集与跨库双重去重**：入池的 500 个视频必须与 **OV25 自身预训练 / SFT 训练集** 按 `video_id`、原库 ID 及视频抽帧感知哈希（pHash）做全量去重，严禁选入原库的 Train Split；同时对多源基准间可能重合的原视频（如 ActivityNet / YouTube 同源片）做跨库去重。

---

## 2. 数据集来源与精选整合方案（7 个零审批开源基准）

**核心原则**：直接整合 **7 个全量托管在 HuggingFace / GitHub、无需复杂学术协议审批** 的高质量开源基准，复用其人工精标答案与原视频；省去 VLM 合成流水线与幻觉重审成本，精力聚焦在 **3–10 min 筛选、跨库与训练集去重、盲测去水留硬、以及薄 Adapter 格式统一**。

### 2.1 各赛道源基准配额表（合计 500 条独立视频）

| 赛道                        | 来源 Benchmark       | HuggingFace / 官方仓库           | 建议视频配额   | 3–10 min 适配情况与精选重点                                                                                                  |
|:------------------------- |:------------------ |:----------------------------- |:--------:|:------------------------------------------------------------------------------------------------------------------- |
| **Track 1**<br>*(170 视频)* | **LongVideoBench** | `longvideobench/LongVideoBench` | **85 条** | 天然自带 **3–10 min 专属时长分桶**，强在 Referring Reasoning（局部细节指代与跨段推理）                                                        |
|                           | **MLVU**           | `MLVU/MVLU`                   | **85 条** | 覆盖 3 min–2h，筛 3–10 min 段；优先挑 **Ego（第一视角）、Count（计数）、Needle（大海捞针）、Order（排序）、Anomaly（异常）** 子任务，贴合 OV25 物理/具身优势        |
| **Track 2**<br>*(170 视频)* | **E.T. Bench**     | `PolyU-ChenLab/ETBench`       | **85 条** | 筛 3–10 min 样本，直接覆盖单区间定位（Span）、瞬时关键点（Point）、多事件重复定位（Multi-Span）与复杂时间指代                                               |
|                           | **TimeLens-Bench** | `TencentARC/TimeLens-Bench`   | **35 条** | 经过人工边界精修去噪的时间定位基准（筛其中较长段 ≥ 3 min，不足可轻放宽至 ≥ 2.5 min），补充高质量边界定位样本                                                    |
|                           | **CG-Bench** *(截窗)* | `CG-Bench` (HF)               | **50 条** | 强项是 **`MCQ + clue_intervals`（证据闭环）与幻觉拒答负样本**；挑选 10–15 min 偏短原片，围绕线索区间裁出 **6–10 min 连续片段**并同步平移时间戳（零幻觉）               |
| **Track 3**<br>*(160 视频)* | **OVO-Bench**      | `JoeLeelyf/OVO-Bench`         | **90 条** | 平均提问时刻 ~7.1 min，完美落在 3–10 min；一站式覆盖 **实时感知（Real-Time）、在线回溯（Backward）、向前主动响应（FAR）**                                   |
|                           | **ProactiveVideoQA** | `wangyueqian/ProactiveVideoQA` | **70 条** | 原片上限即 10 min（含第一视角/日常流），直接提供 **常驻指令 + 主动开口时机 + 纯静默负样本流** *(如流式问答类数量需补充，可用 `mjuicem/StreamingBench` 3–10 min 段替补)* |

### 2.2 视频模态分类

* **`visual_only`（主集，默认 100%）**：过滤掉强依赖字幕/语音的题目，保证主集静音可解。
* **`audio_visual`（可选保留）**：通过 `requires_audio: true` 标记隔离，待 OV25 明确接入音频能力后再开启。

### 2.3 入池基础硬筛门槛（统一预处理脚本）

1. **时长与完整性**：严格卡 `180s <= duration <= 600s`（个别截取片段同步校验平移后时间戳合法），验证视频可读无坏帧、短边分辨率尽量 `≥ 480p / 720p`。
2. **去重优先级**：若同一原始视频同时出现在两个源基准中，只保留**标注信息量更高**的一侧（例如同时有 `MCQ + 时间戳` 的优先于纯 MCQ）。
3. **仅用公开评测 Split**：严禁抽取任何源库的 `train` split，只取 `val` / `test` split。

---

## 3. 考察的核心能力矩阵

聚焦 3 大赛道、**12 项高区分度原子能力**（剔除 3–10 min 下意义不大的超长跨度项，强化密度与精度）：

```mermaid
flowchart TD
    Root["OV25 Benchmark (500 Videos, 3-10min)"] --> T1["Track 1: 中长视频理解"]
    Root --> T2["Track 2: 事件定位与 Grounding"]
    Root --> T3["Track 3: 流式实时理解"]

    T1 --> L1["L1 跨片段多跳推理"]
    T1 --> L2["L2 时空物理状态追踪"]
    T1 --> L3["L3 细粒度事件计数"]
    T1 --> L4["L4 瞬时细节检索 (NIAH)"]
    T1 --> L5["L5 时序先后与差异对比"]

    T2 --> G1["G1 单事件定位 (Span / Point)"]
    T2 --> G2["G2 多事件重复定位 (Multi-Span)"]
    T2 --> G3["G3 证据闭环问答 (Grounded QA)"]
    T2 --> G4["G4 无事件拒答 (Negative)"]

    T3 --> S1["S1 实时瞬时感知 (Real-Time)"]
    T3 --> S2["S2 在线回溯记忆 (Backward)"]
    T3 --> S3["S3 向前主动触发与静默 (Proactive)"]
```

| 赛道          | 能力 ID           | 考察重点                                                         | 对应诊断的模型问题                            |
|:----------- |:---------------:|:------------------------------------------------------------ |:------------------------------------ |
| **Track 1** | **L1 跨片段多跳**    | 串联分散在视频前、中、后段的 2~3 条线索推理                                     | 针对性放大并监控多帧关联掉点问题（如 ERQA 多图弱于单图）      |
|             | **L2 时空物理状态追踪** | 追踪物体/工具在房间、桌面或操作流程中经历多次位置转移与物理状态变更（开/关、装/拆、满/空、损坏/修复）后的结果或过程 | 将 OV25 的空间/物理优势延伸到时间轴，检测跨时序状态覆盖与实体混淆 |
|             | **L3 细粒度计数**    | 统计某特定动作/物体在 3–10 min 内的准确出现次数                                | 对应定量精确输出短板，检测 Token 压缩丢细节、重数/漏数      |
|             | **L4 瞬时细节检索**   | 找出一闪而过（2~5s）的关键视觉细节（数字、小物、异常）                                | 帧率采样过疏漏帧                             |
|             | **L5 时序与对比**    | 非常识事件顺序排序，或对比前后两次操作的细微差异                                     | 全局时序感弱、靠常识脑补                         |
| **Track 2** | **G1 单事件定位**    | 区分长区间 **Span** `[s, e]` 与 <3s 瞬时动作 **Point** `t`             | 检测连续数值/时间编码精度与边界漂移                   |
|             | **G2 多事件定位**    | 找出同一事件在全片中重复出现的**全部**时间段                                     | 找到首次出现即早停、漏召回                        |
|             | **G3 证据闭环 QA**  | 同时答对问题（含物理状态变化原因/结果）并输出真实支撑证据的时间区间                           | 剥离“看错片段但蒙对答案”的伪高分                    |
|             | **G4 无事件拒答**    | 对视频中实际未发生的强干扰查询输出空/未出现                                       | 无论问什么都硬编时间戳的幻觉                       |
| **Track 3** | **S1 实时瞬时感知**   | 流播到 `t` 时刻提问“当下正在发生什么/当前物体状态”（严禁看 `> t` 帧）                   | 混淆历史画面与当下状态                          |
|             | **S2 在线回溯记忆**   | 持续推流中在 `t` 时刻回问 30s / 2min / 5min+ 前的物体位置或动作细节               | 流式 KV-Cache / 记忆压缩遗忘曲线               |
|             | **S3 向前主动触发**   | `t0` 下发常驻物理监控/操作纠错条件，在事件发生窗口主动提醒；纯负样本流保持静默                   | 迟钝漏触发、乱触发、刷屏复读                       |

---

## 4. QA 形式（对齐现有强相关主流 Benchmark）

遵循 **“评测快、确定性高、兼容主流框架”** 原则，直接沿用各赛道已被验证的成熟 QA 范式：

| 赛道与子任务                        | 直接来源基准                               | 采用的 QA 形式                                                         | 核心评测指标                                                 |
|:----------------------------- |:------------------------------------ |:----------------------------------------------------------------- |:------------------------------------------------------ |
| **Track 1：L1 / L2 / L4 / L5** | LongVideoBench / MLVU                | **4~6 选 1 MCQ**（直接沿用原基准高质量干扰项）                                     | Accuracy                                               |
| **Track 1：L3 计数**             | MLVU / OVO-Bench (REC)               | **确定性短答 / MCQ**（计数类优先转确定性整数输出，减少猜题）                                | Exact Match / ±1 Acc                                   |
| **Track 2：G1 / G2 / G4**      | E.T. Bench / TimeLens-Bench / CG-Bench | **连续时间戳结构化输出**：单区间 `[s, e]`、点 `t`、多区间 `[[s1,e1], ...]`、负样本 `[]`   | `mIoU`、`R1@0.3/0.5/0.7`、`Point@±2s`、`Multi-F1`、拒答率     |
| **Track 2：G3 Grounded QA**    | **CG-Bench**                         | **4 选 1 MCQ + 证据时间区间 `[s, e]` 联合输出**（兼顾 MCQ 快评与防盲猜）               | `QA-Acc`、`Evidence-R@0.5`、**`Joint Grounded Acc@0.5`** |
| **Track 3：S1 实时 / S2 回溯**     | **OVO-Bench**                        | 视频流严格因果推至 `t_q` 时刻弹出 **2~5 选 1 MCQ**                              | Real-Time Acc、Backward Acc（按回溯时长分桶）                    |
| **Track 3：S3 主动触发**           | **OVO-Bench (FAR) / ProactiveVideoQA** | `t0` 下发常驻条件，随后按步长（如 1s）逐拍决定输出 `<SILENT>` 或一句简短触发提醒（含 20% 纯负样本静默流） | 窗口命中 `Event-F1`、平均延迟 `Mean Delay`、负样本静默率 `Specificity` |

### 4.1 评测口径与监控规范（对齐现有 OV25 内部复测标准）

* **原始分 vs. 格式重试分分离汇报**：评测脚本必须同时记录 **原始单次推理分（Raw Score）**、**未解析率（Unparsed Rate）** 及 **格式重试分（Retry Score）**，便于在监控 `35B-A3B Stage 2 → Stage 3` 等模型演进时，区分提分来自“结构化指令对齐”还是“真实时空能力提升”。
* **多帧/跨度衰减切片**：自动按证据跨度（`<1 min`、`1–4 min`、`>4 min`）输出分项成绩，持续追踪多帧视觉整合能力（对应 ERQA 多图短板）。
* **推理耗时同步埋点**：Track 3 流式赛道同步记录 `Mean Delay` 与单步推理耗时，为后续对比 Instruct vs. Thinking 版本的“效果-实时性权衡”留好基线。

---

## 5. 数据集格式规范（Unified JSONL Schema）

### 5.1 目录结构

```text
ov25_benchmark/
├── videos/                         # 500 条标准 MP4（统一按 source 分目录）
├── meta/
│   └── videos.jsonl                # 视频元数据、原库映射与去重指纹
├── annotations/
│   ├── track1_video_qa.jsonl       # Track 1 中长视频理解
│   ├── track2_grounding.jsonl      # Track 2 事件定位 / Grounded QA / 负样本
│   └── track3_streaming.jsonl      # Track 3 流式实时问答与主动触发会话
└── qc_logs/
    └── qc_summary.json             # 流水线质检漏斗与抽检报告
```

### 5.2 视频元信息（`meta/videos.jsonl`）

```json
{
  "video_id": "ov25_lvb_0012",
  "source_benchmark": "longvideobench",
  "source_orig_id": "yt_abc123xyz",
  "clip_offset_sec": [0.0, 348.5],
  "video_path": "videos/longvideobench/ov25_lvb_0012.mp4",
  "duration_sec": 348.5,
  "fps": 30.0,
  "resolution": [1280, 720],
  "domain": "instructional",
  "has_audio": true,
  "video_phash": "a9f4c210e8..."
}
```

### 5.3 Track 1 & Track 2 样本格式示例

#### Track 1（精选自 LongVideoBench / MLVU，附带来源溯源与盲测标记）

```json
{
  "sample_id": "ov25_t1_l1_0045",
  "video_id": "ov25_lvb_0012",
  "source_benchmark": "longvideobench",
  "source_sample_id": "lvb_val_0391",
  "track": "long_video",
  "capability": "L1_multi_hop",
  "qa_format": "mcq_4",
  "requires_audio": false,
  "question": "在视频前半段被放进蓝色收纳盒的那把工具，最终在后半段被用来处理哪个部件？",
  "options": [
    "A. 左侧金属支架的固定螺丝",
    "B. 底部塑料卡扣",
    "C. 顶部电源线接口",
    "D. 侧面散热风扇滤网"
  ],
  "ground_truth": {
    "answer": "A",
    "clue_intervals": [[45.0, 58.0], [284.0, 299.5]],
    "is_negative": false
  },
  "qc_meta": {
    "train_dedup_pass": true,
    "blind_0f_pass": true,
    "sparse_8f_pass": true,
    "asr_only_pass": true,
    "spot_checked": false
  }
}
```

#### Track 2（精选自 E.T. Bench / TimeLens-Bench / CG-Bench）

```json
{
  "sample_id": "ov25_t2_g3_0102",
  "video_id": "ov25_cg_0018",
  "source_benchmark": "cg_bench",
  "source_sample_id": "cg_q_1842",
  "track": "grounding",
  "capability": "G3_grounded_qa",
  "qa_format": "mcq_with_clue",
  "grounding_type": "span",
  "requires_audio": false,
  "question": "操作员第二次冲洗完砧板后，紧接着切了哪一种食材？同时给出该切菜动作的时间段。",
  "options": ["A. 胡萝卜", "B. 洋葱", "C. 土豆", "D. 青椒"],
  "ground_truth": {
    "answer": "B",
    "clue_intervals": [[214.0, 238.5]],
    "point_timestamp": null,
    "point_tolerance_sec": null,
    "is_negative": false
  },
  "qc_meta": {
    "train_dedup_pass": true,
    "blind_0f_pass": true,
    "timestamp_sanity_pass": true,
    "spot_checked": true
  }
}
```

### 5.4 Track 3 流式会话格式（精选自 OVO-Bench / ProactiveVideoQA）

```json
{
  "sample_id": "ov25_t3_session_0031",
  "video_id": "ov25_pqa_0019",
  "source_benchmark": "proactive_video_qa",
  "source_sample_id": "pqa_ego_204",
  "track": "streaming",
  "capability": "S3_proactive_trigger",
  "qa_format": "streaming_proactive",
  "requires_audio": false,
  "stream_config": {
    "clip_start_sec": 0.0,
    "clip_end_sec": 420.0,
    "eval_step_sec": 1.0
  },
  "events": [
    {
      "event_id": "e1_prompt",
      "event_type": "user_prompt",
      "timestamp_sec": 3.0,
      "content": "请帮我盯着模型组装过程，一旦出现把车轮装反或掉落的情况，立刻提醒我。"
    },
    {
      "event_id": "e2_trigger",
      "event_type": "proactive_trigger",
      "is_negative": false,
      "t_earliest": 265.0,
      "t_ideal": 267.0,
      "t_latest": 272.0,
      "reference_answer": "车轮刚刚掉落了，请注意重新安装。"
    }
  ],
  "qc_meta": {
    "train_dedup_pass": true,
    "causal_order_pass": true,
    "spot_checked": true
  }
}
```

---

## 6. 精选组合数据的轻量三步质检方案

由于所有样本均来自已有人工精标 Benchmark（无 VLM 合成幻觉问题），质检重点从“抓合成幻觉”转向 **“防训练集泄露 + 去水留硬 + 防格式映射 Bug”**。

### 6.1 第一步：去重与格式硬校验

1. **训练集与跨库去重**：
   * 仅从各源基准的 `val / test` split 抽样；
   * 提取候选视频的 `source_orig_id`（如 YouTube ID / 原库文件 ID）及抽帧感知哈希（pHash），同时做 **① 与 OV25 训练集去重** 和 **② 7 个源基准之间跨库去重**（防同一段 ActivityNet / YouTube 视频在两个赛道重复出现）。
2. **时间戳与因果硬校验**：
   * 统一将所有时间戳规范转换为 `float` 秒数；
   * 校验 `0 <= start < end <= duration_sec`（涉及 CG-Bench 截窗的样本，额外校验平移后 `clue_intervals` 完整落在裁剪区间内且前后保留 ≥ 10s 缓冲）；
   * 流式样本严格校验 `referenced_history_spans.end < query.timestamp_sec` 及 `user_prompt.t < t_earliest <= t_latest <= clip_end`。
3. **选项与文本静态检查**：
   * 统一选项前缀格式（如统一规范为 `["A. ...", "B. ...", "C. ...", "D. ..."]` + `answer: "A"`）；
   * 检查无空选项、无重复选项、无乱码。

### 6.2 第二步：盲测“去水留硬”提纯

从各源基准先按 3–10 min **多捞 2~3 倍候选（约 4,000~5,000 题）**，跑一遍轻量盲测把简单水题洗掉，精选最硬的 **500 视频 / ~1,800 题** 入库：

1. **0 帧盲测（Text-Only）**：去掉视频，只把题干和选项喂给 2 个强 LLM → 能稳定蒙对的常识题/选项泄密题直接踢掉。
2. **极稀疏帧盲测（Sparse 4–8 Frames）**：对 Track 1 候选均匀抽 8 帧喂强 VLM → 8 帧即可答对的静态/浅层题优先淘汰，保留真需要看懂多帧时序的难题。
3. **纯字幕过滤（ASR-Only）**：对带语音视频仅喂 Whisper 字幕跑强 LLM → 纯靠听旁白就能答对的题移出 `visual_only` 主集。

### 6.3 第三步：5% 轻人工抽检（防 Adapter 转换与截窗 Bug）

由于原题真值已由原 Benchmark 人工把关，无需大面积重审语义，只需对 **每个源基准随机抽检 10~15 题（总计约 80~100 题，占比 ~5%）**，重点核查 4 项工程映射问题：

1. 选项字母与正确选项文本在 Adapter 转换后是否 100% 对齐（防字母错位）；
2. 经过截窗平移的样本（如 CG-Bench 切片），播放对应 `clue_intervals` 画面是否与题干事件严丝合缝；
3. 流式样本在 `timestamp_sec` 处截断后，画面是否确实不含未来泄露且题目清晰可答；
4. 抽检样本无坏片、无截断错误、人工可答率 **≥ 90%** 即正式封板入库。
