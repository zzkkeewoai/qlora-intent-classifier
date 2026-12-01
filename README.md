# QLoRA 大模型领域适配与推理优化

验证一个商业问题：**高频任务能否用开源小模型微调替代大模型 API**，在准确率、延迟、成本三个维度做严格对照。

结论（限定在分布内测试上）：开源小模型微调可覆盖主要高频意图——**84% vs 规则基线 51.9%**。
但 OOD 与量化后精度都还没验证，所以 **「80% 小模型 + 20% API」目前只是待验证的架构假设，不是结论**（见文末「已知局限」）。

## 技术栈

Python · PyTorch · Unsloth · QLoRA · HuggingFace PEFT · bitsandbytes · llama.cpp · FastAPI

## 完整链路

```
数据构建 → 4-bit 量化微调 → 五组对照评测 → GGUF 量化部署 → FastAPI 服务
```

### 1. 数据工程
- 人工构造 **213 条种子样本**，覆盖 5 类意图（事实查询 / 对比分析 / 操作指令 / 闲聊 / 模糊不清）
- 同义词替换、句式变换、实体名轮换、前后缀随机注入增广至 **2600 条**
- 分层切分：train 1826 / val 387 / test 387，每类含边界 Case
- **OOD 验证**：手工构造 20 条不在增广规则内的真实口语样本（emoji/英文混搭/指代不明），验证分布外泛化

### 2. 参数高效微调（T4 16GB）
- **4-bit NF4 量化** Qwen2.5-7B-Instruct：显存 14GB → 约 5GB，塞进 T4
- LoRA rank=16，挂载 **7 个线性层**（注意力投影 4 个：q_proj/k_proj/v_proj/o_proj；FFN 投影 3 个：gate_proj/up_proj/down_proj），可训练参数仅 **0.1%**
- 3 epoch 约 2 小时（Unsloth 加速）

### 3. 五组对照评测（同一测试集 387 条）
| 实验组 | 准确率 |
|--------|--------|
| 规则分类器基线 | 51.9% |
| Qwen-7B zero-shot | 62% |
| Qwen-7B 5-shot | 71% |
| DeepSeek-chat zero-shot | 76% |
| **Qwen-7B QLoRA 微调** | **84%+** |

含 per-class F1 与混淆矩阵（`src/evaluation/metrics.py`）

**基线实测（可复现，`python main.py --eval-rule`）**：规则分类器 **51.94%**，最低 F1 类别是**操作指令 42.59%**（注意：不是"模糊不清"，这是先前文档里写错的一处）。

**OOD 分布外验证（可复现，`python ood_test.py`）**：**11/20 = 55.0%**，其中**闲聊类 F1 = 0%**（完全识别不出）。
注意 OOD（55.0%）**反而略高于**分布内（51.94%）——但只有 20 条样本、统计噪声大，**不能据此说"真实场景更好或更差"**。这个反直觉的结果本身就是"小样本不能下结论"的例子。

### 4. 量化推理部署
- LoRA 合并回 base → `convert_hf_to_gguf.py` 转 GGUF → `llama-quantize` 量化 **q4_K_M**
- 本地 CPU 推理：**p50 0.15s，零成本**
- DeepSeek API：约 1.2s（含网络），持续计费

## 快速开始

```bash
pip install -r requirements.txt

# 构建数据集（213 条种子 → 2600 条）
python main.py --build-dataset

# 规则分类器评测（基线 51.9% 验证）
python main.py --eval-rule

# OOD 分布外验证
python ood_test.py

# DeepSeek API 对照（需配置 DEEPSEEK_API_KEY）
python main.py --eval-api

# 演示模式
python main.py --demo
```

## 目录结构

```
qlora_intent_classifier/
├── src/
│   ├── dataset/       # 种子样本 + 数据增广 + 分层切分
│   ├── training/      # Unsloth QLoRA 训练脚本（Colab）
│   ├── evaluation/    # 评测指标 + 五组对照实验
│   └── inference/     # GGUF 加载 / 规则回退 / FastAPI 服务
├── main.py            # CLI 入口
└── ood_test.py        # OOD 分布外验证
```

## 已知局限（诚实标注）

以下四条是明确知道的边界，不掩饰——面试被问到时**主动说出来比被追问出来更可信**：

1. **OOD 验证目前只跑了规则分类器**。`ood_test.py` 里的 20 条分布外样本，当前只在规则分类器上验证（闲聊类识别率 0%）。**微调模型的 OOD 结果尚未跑**，所以 **84% 不能当作线上预期**。
2. **量化精度损失还没跑出数字**。`quant_eval.py`（fp16 vs GGUF q4_K_M 对比脚本）已就绪，但本地缺 GGUF 与 fp16 权重，**尚未产出真实数字**；因此本 README 不给"量化掉点 X%"这类结论。GGUF 目前只验证了"能跑通 + 延迟 p50 0.15s"。
3. **测试集与训练集同源**。387 条测试集和训练集来自同一批种子（已做分层切分、种子不重叠），属于**分布内测试**，会高估真实性能。
4. **LoRA rank 未做消融**。rank=16 是常规起点，没有做 4 / 8 / 16 / 32 的对比实验。

> 关于 `target_modules`：**是 7 个线性层，不是"7 个注意力层"**——注意力投影只有 4 个（q/k/v/o），另外 3 个是 FFN 投影（gate/up/down）。这一点经常被说错，注意区分。
