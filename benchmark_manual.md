# DiffusionGemma 评测操作手册

> 适用对象：负责模型评测的会话/Agent
> 文档版本：v1.0
> 更新日期：2026-07-19
> 服务器：Spark (192.168.137.174)

---

## 一、环境准备

### 1.1 登录 Spark

```bash
ssh dhy@192.168.137.174
```

### 1.2 激活虚拟环境

**注意：必须使用 `venv`（不是 `venv_cu130`），因为 `datasets==3.6.0` 安装在此环境中**

```bash
cd /home/dhy/train-workspace
source venv/bin/activate
```

验证环境：
```bash
python3 -c "import datasets; print(datasets.__version__)"
# 应输出 3.6.0（支持 trust_remote_code）
```

### 1.3 设置 HF_HOME（避免权限问题）

```bash
export HF_HOME=/home/dhy/hf_datasets_cache
```

建议添加到 `~/.bashrc`：
```bash
echo 'export HF_HOME=/home/dhy/hf_datasets_cache' >> ~/.bashrc
```

---

## 二、评测脚本位置

```
/home/dhy/model-eval/scripts/benchmark_extended.py
```

脚本已配置为**离线模式**，所有数据集已预下载到缓存目录，评测时无需联网。

---

## 三、支持的评测任务（19 项）

### 3.1 任务列表

| 任务名称 | 类别 | 数据集规模 | 说明 |
|----------|------|-----------|------|
| `mmlu` | 知识推理 | ~15K | 经典多任务语言理解 |
| `mmlu_pro` | 知识推理 | ~12K | 专业级多学科推理（10选项） |
| `mmmlu` | 知识推理 | ~196K | 多语言大规模多任务 |
| `arc_challenge` | 知识推理 | ~2.5K | 科学考试-挑战级 |
| `arc_easy` | 知识推理 | ~5.2K | 科学考试-简单级 |
| `hellaswag` | 常识推理 | ~10K | 句子补全/常识推理 |
| `truthfulqa` | 真实性 | ~817 | 真实性问题回答 |
| `winogrande` | 代词消歧 | ~1.3K | 代词指代消解 |
| `gsm8k` | 数学推理 | ~1.3K | 小学数学应用题 |
| `hendrycks_math` | 数学推理 | ~7.5K | 7个子类竞赛数学 |
| `math500` | 数学推理 | 500 | 精选竞赛数学问题 |
| `aime_2024` | 数学推理 | 30 | 美国数学邀请赛 |
| `aime_2025` | 数学推理 | 30 | 美国数学邀请赛 |
| `aime_2026` | 数学推理 | 30 | 美国数学邀请赛 |
| `gpqa_diamond` | 科学问答 | 198 | 研究生级科学问答 |
| `ifeval` | 指令遵循 | 541 | 指令格式遵循评估 |
| `cruxeval` | 代码推理 | 800 | 代码输入输出预测 |
| `longbench_narrativeqa` | 长上下文 | 200 | 长叙事问答（avg 108K chars） |
| `longbench_qasper` | 长上下文 | 200 | 学术论文问答 |
| `longbench_hotpotqa` | 长上下文 | 200 | 多跳推理问答 |

### 3.2 数据集缓存位置

```
/home/dhy/hf_datasets_cache/combined_hf_cache/          # 新部署数据集
/home/dhy/hf_datasets_cache/hf_eval_datasets_s1yeknlj/  # 原有数据集
/home/dhy/hf_datasets_cache/hub/                         # CRUXEval, LongBench
```

---

## 四、运行评测

### 4.1 完整评测（全部 19 项）

```bash
cd /home/dhy/model-eval/scripts
source /home/dhy/train-workspace/venv/bin/activate

export HF_HOME=/home/dhy/hf_datasets_cache

python benchmark_extended.py \
  --model /path/to/your/model \
  --api-url http://localhost:8000/v1/chat/completions
```

### 4.2 指定特定任务

```bash
python benchmark_extended.py \
  --model /path/to/your/model \
  --tasks mmlu_pro mmmlu gpqa_diamond math500 \
  --max-samples 100
```

### 4.3 限制样本数（快速测试）

```bash
python benchmark_extended.py \
  --model /path/to/your/model \
  --max-samples 50 \
  --tasks mmlu_pro math500 aime_2026
```

### 4.4 常用任务组合

**核心能力评测（推荐）**：
```bash
python benchmark_extended.py \
  --model /path/to/your/model \
  --tasks mmlu_pro mmmlu hendrycks_math gpqa_diamond math500 aime_2026 ifeval cruxeval
```

**快速冒烟测试**：
```bash
python benchmark_extended.py \
  --model /path/to/your/model \
  --max-samples 10 \
  --tasks mmlu_pro math500 gpqa_diamond
```

---

## 五、启动推理服务

评测前需确保推理服务已启动。以下是启动 DiffusionGemma + LoRA 的示例：

### 5.1 使用 SGLang 启动

```bash
source /home/dhy/train-workspace/venv/bin/activate

python -m sglang.launch_server \
  --model /home/dhy/models/diffusiongemma-26B-A4B-it-abliteration \
  --lora-paths /home/dhy/train-workspace/outputs/staged_s1/checkpoint-latest \
  --port 8000 --tp 1
```

### 5.2 使用 vLLM 启动（备用）

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /home/dhy/models/diffusiongemma-26B-A4B-it-abliteration \
  --port 8000 \
  --tensor-parallel-size 1
```

### 5.3 验证服务状态

```bash
curl http://localhost:8000/v1/models
```

---

## 六、参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `/home/dhy/train-workspace/models/diffusiongemma-merged-17500` | 模型路径或名称 |
| `--api-url` | `http://localhost:8000/v1/chat/completions` | OpenAI-compatible API 地址 |
| `--max-samples` | None（全部） | 每个任务的最大样本数 |
| `--tasks` | None（全部） | 指定要运行的任务列表 |

---

## 七、结果输出

### 7.1 控制台输出

运行完成后会显示汇总表格：

```
============================================================
SUMMARY
============================================================
mmlu_pro             0.6234 (623/1000)
mmmlu                0.7156 (1403/1960)
hendrycks_math       0.4521 (339/750)
gpqa_diamond         0.6818 (135/198)
aime_2026            0.2333 (7/30)
math500              0.4860 (243/500)
ifeval               0.8910 (482/541)
cruxeval             0.3125 (250/800)
longbench_narrativeqa 0.4200 (84/200)
...

Total time: 45.3 minutes
```

### 7.2 结果文件

结果自动保存到：
```
/home/dhy/model-eval/results/
```

文件名格式：
```
{model_name}_extended_results.json
```

### 7.3 结果文件格式

```json
{
  "mmlu_pro": {
    "accuracy": 0.6234,
    "total": 1000,
    "correct": 623
  },
  "gpqa_diamond": {
    "accuracy": 0.6818,
    "total": 198,
    "correct": 135
  },
  ...
}
```

---

## 八、与官方分数对比

| 评测 | 官方 DiffusionGemma | 我们的评测 | 说明 |
|------|---------------------|-----------|------|
| MMLU Pro | 77.6% | ✅ 可测 | 直接对比 |
| AIME 2026 | 69.1% | ✅ 可测 | 注意：官方是 pass@1 还是 maj@k？ |
| GPQA Diamond | 73.2% | ✅ 可测 | 直接对比 |
| MMMLU | 81.5% | ✅ 可测 | 直接对比 |
| LiveCodeBench | 69.1% | ❌ 未部署 | 数据集找不到 |
| Codeforces ELO | 1429 | ❌ 未部署 | 需要在线评测系统 |
| Tau2 | 56.2% | ❌ 未部署 | 数据集找不到 |
| HLE | 11.0% | ❌ 未部署 | 数据集找不到 |
| BigBench Extra Hard | 47.6% | ⚠️ 有困难 | 脚本不兼容 |

**注意**：
- 官方分数可能使用不同的评测协议（如 pass@1 vs maj@k，few-shot vs zero-shot）
- 我们的评测默认使用 zero-shot + greedy decoding
- 对比时请确认评测条件一致

---

## 九、常见问题

### Q1: 运行评测时提示 `ModuleNotFoundError: No module named 'datasets'`

**解决**：确保激活了正确的虚拟环境
```bash
source /home/dhy/train-workspace/venv/bin/activate
# 不是 venv_cu130！
```

### Q2: 运行评测时提示 `RuntimeError: Dataset scripts are no longer supported`

**解决**：datasets 库版本不对，需要降级到 3.6.0
```bash
source /home/dhy/train-workspace/venv/bin/activate
pip install 'datasets==3.6.0'
```

### Q3: 提示 `PermissionError` 访问 huggingface 缓存

**解决**：设置 HF_HOME 环境变量
```bash
export HF_HOME=/home/dhy/hf_datasets_cache
```

### Q4: 推理服务启动失败

**检查**：
```bash
nvidia-smi  # 查看 GPU 状态
ps aux | grep python  # 查看是否有进程占用端口
```

### Q5: 某些任务运行很慢

**建议**：使用 `--max-samples` 限制样本数进行快速测试
```bash
python benchmark_extended.py --model MODEL --max-samples 50
```

### Q6: LongBench 评测时提示上下文太长

**说明**：LongBench 的 narrativeqa 平均上下文长度为 108K 字符。当前脚本已截断到 8000 字符。如需测试完整长上下文能力，需修改脚本中的截断参数或确保模型支持长上下文推理。

---

## 十、快速参考卡

```bash
# 1. 登录
ssh dhy@192.168.137.174

# 2. 激活环境
cd /home/dhy/train-workspace && source venv/bin/activate
export HF_HOME=/home/dhy/hf_datasets_cache

# 3. 启动推理服务（如未启动）
python -m sglang.launch_server \
  --model MODEL_PATH \
  --port 8000 --tp 1

# 4. 运行完整评测
cd /home/dhy/model-eval/scripts
python benchmark_extended.py --model MODEL_PATH

# 5. 查看结果
cat /home/dhy/model-eval/results/*_extended_results.json
```

---

## 附录：数据集详情

### A.1 CRUXEval
- **类型**：代码推理
- **任务**：给定 Python 函数和输入，预测输出
- **字段**：`code`, `input`, `output`
- **评测方式**：exact match

### A.2 LongBench
- **类型**：长上下文理解
- **子集**：narrativeqa, qasper, hotpotqa, multifieldqa_en, trec, lcc, repobench-p
- **平均上下文长度**：~108K 字符（narrativeqa）
- **评测方式**：答案包含匹配

### A.3 IFEval
- **类型**：指令遵循
- **注意**：当前为简化版，仅检查模型是否响应
- **完整版**：需要规则引擎验证（长度、关键词等）

---

*本文档由 Kimi Agent 生成，如有问题请联系维护者。*
