# DiffusionGemma Benchmark Suite

> 专为 DiffusionGemma 26B A4B 设计的评测套件，覆盖知识推理、数学推理、代码生成、指令遵循、长上下文等维度。

## 快速开始

```bash
# 1. 登录 Spark 服务器
ssh dhy@192.168.137.174

# 2. 激活环境
cd /home/dhy/train-workspace
source venv/bin/activate
export HF_HOME=/home/dhy/hf_datasets_cache

# 3. 启动推理服务
python -m sglang.launch_server \
  --model /home/dhy/models/diffusiongemma-26B-A4B-it-abliteration \
  --port 8000 --tp 1

# 4. 运行评测
cd /home/dhy/model-eval/scripts
python benchmark_extended.py --model MODEL_PATH
```

## 支持的评测（19项）

| 类别 | 评测 | 规模 |
|------|------|------|
| 知识推理 | MMLU-Pro, MMMLU, MMLU, ARC, HellaSwag, TruthfulQA, WinoGrande | 15K~196K |
| 数学推理 | Hendrycks Math, MATH-500, AIME 2024/2025/2026, GSM8K | 30~7.5K |
| 科学问答 | GPQA Diamond | 198 |
| 代码评测 | HumanEval, MBPP, HumanEvalPack, CRUXEval | 164~800 |
| 指令遵循 | IFEval | 541 |
| 长上下文 | LongBench (7子集) | 150~500 |

## 详细文档

- [评测操作手册](benchmark_manual.md) - 完整使用指南

## 环境要求

- Python 3.12+
- datasets==3.6.0 (需要 trust_remote_code 支持)
- CUDA-capable GPU (推荐 128GB 统一内存)
- 预下载数据集缓存（无需联网评测）

## 与官方分数对比

| 评测 | 官方分数 | 我们的状态 |
|------|----------|-----------|
| MMLU Pro | 77.6% | ✅ 可测 |
| AIME 2026 | 69.1% | ✅ 可测 |
| GPQA Diamond | 73.2% | ✅ 可测 |
| MMMLU | 81.5% | ✅ 可测 |
| LiveCodeBench | 69.1% | ❌ 未部署 |
| BigBench Extra Hard | 47.6% | ⚠️ 困难 |

## License

MIT
