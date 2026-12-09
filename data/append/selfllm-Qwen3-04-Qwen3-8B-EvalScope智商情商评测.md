# 04-Qwen3-8B EvalScope 智商情商评测

## 大模型评测是什么

大语言模型评测是指对大语言模型（LLM）在多种任务和场景下的性能进行全面评估的过程。评测的目的是衡量模型的通用能力、特定领域表现、效率、鲁棒性、安全性等多方面性能，以便优化模型设计、指导技术选型和推动模型在实际应用中的部署。

评测的主要内容包括以下几个方面：

- 通用能力：评估模型在语言理解、生成、推理等方面的基础能力。

- 特定领域表现：针对特定任务（如数学推理、代码生成、情感分析等）的性能评估。

- 效率与资源消耗：包括模型的训练和推理时间、计算资源需求等。

- 鲁棒性与可靠性：评估模型在面对噪声、对抗攻击或输入扰动时的稳定性。

- 伦理与安全性：检测模型是否会产生有害内容、是否存在偏见或歧视。

EvalScope 是魔搭社区官方推出的模型评测与性能基准测试框架，内置多个常用测试基准和评测指标，如 MMLU、CMMLU、C-Eval、GSM8K、ARC、HellaSwag、TruthfulQA、MATH 和 HumanEval 等；支持多种类型的模型评测，包括 LLM、多模态 LLM、embedding 模型和 reranker 模型。EvalScope 还适用于多种评测场景，如端到端 RAG 评测、竞技场模式和模型推理性能压测等。此外，通过 ms-swift 训练框架的无缝集成，可一键发起评测，实现了模型训练到评测的全链路支持。

官网地址：https://evalscope.readthedocs.io/zh-cn/latest/get_started

# EvalScope 评测使用方法

## 环境准备

本文基础环境如下：

```

----------------

ubuntu 22.04

python 3.12

Cuda  12.4

PyTorch  2.5.1

----------------

```

**pip 安装 EvalScope：**

```

pip install evalscope                # 安装 Native backend (默认)

# 额外选项

pip install evalscope[opencompass]   # 安装 OpenCompass backend

pip install evalscope[vlmeval]       # 安装 VLMEvalKit backend

pip install evalscope[rag]           # 安装 RAGEval backend

pip install evalscope[perf]          # 安装 模型压测模块 依赖

pip install evalscope[all]           # 安装所有 backends (Native, OpenCompass, VLMEvalKit, RAGEval)

VLLM_USE_MODELSCOPE=true vllm serve /root/autodl-tmp/Qwen/Qwen3-8B --served-model-name Qwen3-8B --max_model_len 8192 --enable-reasoning --reasoning-parser deepseek_r1

```

### 步骤二： **执行评测**

我们可以使用 EvalScope 命令进行评测，直接在终端输入以下命令：

```bash

evalscope eval \

--model Qwen3-8B \

--api-url http://localhost:8000/v1 \

--api-key EMPTY \

--eval-type service \

--eval-batch-size 16 \

--datasets iquiz \

--work-dir outputs/Qwen3-8B

```

也可以使用 Python 命令进行评测：

新建 eval_api.py 文件，并输入以下代码：

新建一个 bash 窗口，也就是终端中执行。

控制台运行`python eval_api.py`命令即可。

等待 3 分钟左右评测就完成啦，控制台输出的结果如下图所示：

实验结果可能有误差，因为在评测任务配置中我们把 temperature 调到了 1.0，如果调小一些，可能会得到更精确的结果。

可以看到模型的得分还是不错的，模型评测的文件保存在`/root/autodl-tmp/outputs/Qwen3-8B/20250502_002809/reviews/Qwen3-8B`目录下。

## EvalScope 简介：

- EvalScope 支持多种模型评测 backend，包括 OpenAI API、OpenCompass、VLMEvalKit、RAGEval 等。

- EvalScope 也支持自定义评测任务和数据集，支持多种评测指标。

模型评测对于验证和优化大模型至关重要。通过评测，我们可以全面了解模型的性能、能力边界及潜在问题，确保其在实际应用中的表现符合预期，并推动持续改进。此外，评测还能检测模型的公平性和安全性，提升用户体验，并为不同模型间的对比分析提供客观依据。最终，评测结果为后续版本迭代提供了关键数据支持，保障模型在实际场景中的可靠性和有效性。
