# OV25 Video Benchmark 原型工具包

基于 [OV25_Video_Benchmark_Design.md](OV25_Video_Benchmark_Design.md) 搭建的零依赖原型脚手架（纯 Python 3.9+ 标准库即可运行核心转换、质检与评测流程）。

## 目录结构

```text
.
├── OV25_Video_Benchmark_Design.md       # Benchmark 设计规格文档
├── ov25_bench/
│   ├── schema.py                        # 统一数据模型、JSONL 读写与扁平导出
│   ├── adapters/
│   │   ├── base.py                      # 时间解析、选项规范化、截窗平移工具
│   │   ├── longvideobench.py            # Track 1 Adapter (LongVideoBench)
│   │   ├── et_bench.py                  # Track 2 Adapter (E.T. Bench)
│   │   └── ovo_bench.py                 # Track 3 Adapter (OVO-Bench)
│   ├── qc/
│   │   ├── validator.py                 # Step 1: 训练集去重、跨库去重、时长/边界/流式因果硬检
│   │   └── blind_filter.py              # Step 2: 0 帧纯文本 / ASR 盲测去水（OpenAI-compat API）
│   └── eval/
│       └── metrics.py                   # 三赛道评测指标（含 Raw / Unparsed / Retry 分离统计）
├── scripts/
│   ├── download_prototype_sources.py    # 拉取首批 3 个原型基准的标注 JSON（~7 MB）
│   ├── fetch_prototype_videos.py        # 通过 HTTP Range 精准抽取指定条数真 MP4（不落盘大 tar）
│   ├── extract_frames_macos.swift       # macOS 原生 AVFoundation 硬件加速抽帧辅助
│   ├── run_api_baseline.py              # 零 GPU 通用 OpenAI 兼容多模态 API 推理脚本（支持 0 帧盲测与全三赛道）
│   ├── build_prototype.py               # 一键转换 + 质检 + 导出标准 JSONL 原型
│   └── evaluate_predictions.py          # 模型预测打分 CLI
└── tests/
    ├── fixtures/                        # 贴近真实格式的最小测试样例
    └── test_end_to_end.py               # 全链路自动化自测
```

## 快速上手

### 1. 运行端到端自测（验证环境与全链路逻辑）
```bash
python3 -m unittest discover -s tests -v
```

### 2. 用内置样例一键试跑构建 + 评测 CLI
```bash
# 构建原型目录
python3 scripts/build_prototype.py \
  --lvb tests/fixtures/lvb_val_sample.json \
  --etbench tests/fixtures/etbench_sample.json \
  --ovo tests/fixtures/ovo_bench_sample.json \
  --train-exclude-ids tests/fixtures/train_exclude.txt \
  --out /tmp/ov25_proto_demo \
  --export-flat

# 对样例预测打分
python3 scripts/evaluate_predictions.py \
  --bench-dir /tmp/ov25_proto_demo \
  --preds tests/fixtures/sample_predictions.jsonl
```

### 3. 拉取真实开源基准元数据并构建 30~50 视频原型
```bash
# 免认证直接拉取 E.T. Bench + OVO-Bench 标注 JSON（~5.7 MB，零外部依赖）
python3 scripts/download_prototype_sources.py --sources et_bench ovo_bench

# LongVideoBench 在 HF 上为 gated: auto，先在页面点一下 Agree 后带 HF_TOKEN 拉取：
# https://huggingface.co/datasets/longvideobench/LongVideoBench
HF_TOKEN=hf_xxx python3 scripts/download_prototype_sources.py --sources longvideobench

# 可选：通过 HTTP Range 直接从远端 tar 中精准抽取 45 条真 MP4（不落盘 250GB+ 完整包，约占 2.2 GB）
HF_TOKEN=hf_xxx python3 scripts/fetch_prototype_videos.py \
  --per-source 15 \
  --max-file-mb 150 \
  --out ov25_benchmark_proto

# 构建原型（加上 --only-existing-videos 即可与本地已下载的 MP4 100% 一一对齐）
python3 scripts/build_prototype.py \
  --lvb raw_sources/longvideobench/lvb_val.json \
  --etbench raw_sources/et_bench/etbench_txt_v1.0.json \
  --ovo raw_sources/ovo_bench/ovo_bench_new.json \
  --only-existing-videos \
  --out ov25_benchmark_proto \
  --export-flat
```

### 4. 零 GPU 跑通用多模态 API 基线摸底（支持 0 帧盲测 vs. 视觉对照）
支持任意 OpenAI 兼容视觉接口（如 `deepseek-flash`、Qwen-VL、GPT-4o、本地 vLLM 等）：
```bash
# 0 帧纯文本盲测对照
OPENAI_API_KEY=sk_xxx python3 scripts/run_api_baseline.py \
  --bench-dir ov25_benchmark_proto \
  --api-base https://api.deepseek.com/v1 \
  --model deepseek-flash \
  --tracks 1 3 --zero-frame \
  --out ov25_benchmark_proto/runs/blind0f.jsonl

# 全三赛道视觉摸底（Linux 自动用 ffmpeg，macOS 自动用原生 AVFoundation）
OPENAI_API_KEY=sk_xxx python3 scripts/run_api_baseline.py \
  --bench-dir ov25_benchmark_proto \
  --api-base https://api.deepseek.com/v1 \
  --model deepseek-flash \
  --tracks 1 2 3 \
  --out ov25_benchmark_proto/runs/visual.jsonl

# 出分
python3 scripts/evaluate_predictions.py \
  --bench-dir ov25_benchmark_proto \
  --preds ov25_benchmark_proto/runs/visual.jsonl
```
