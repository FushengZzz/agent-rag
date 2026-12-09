# 3-MiniMax-M2 SGLang 部署调用

## SGLang 简介

`SGLang` 是一个面向大语言模型的高性能部署推理框架，提供开箱即用的推理加速与 OpenAI 兼容接口。它支持长上下文推理、流式输出、多卡并行（如张量并行与专家并行）、工具调用与“思考内容”解析等能力，便于将最新模型快速落地到生产环境。

在工程实践上，`SGLang` 以简洁的启动方式和稳定的服务能力为特点：后端通过 `sglang.launch_server` 一条命令即可启动，前端可以直接沿用现有的 OpenAI SDK 或 HTTP 调用链路，无需额外适配成本。对于需要高吞吐、低时延与可观测性的场景，`SGLang` 也提供了灵活的内存管理与并行参数，便于在不同规模的 GPU 集群上达到性价比最优。

本文以 MiniMax-M2 为模型基座，演示如何完成模型下载、服务启动与客户端调用，并给出常见参数建议，帮助你快速搭建可用的推理服务。

## 环境准备

基础环境（参考值）：

```
----------------
ubuntu 22.04
python 3.12
cuda 13.0
pytorch 2.8.0
GPU Compute Capability ≥ 7.0
----------------
```

> 可用 `nvidia-smi` 与 `python -c "import torch;print(torch.version.cuda, torch.cuda.is_available())"` 自检 CUDA / PyTorch。

显存与推荐配置（按官方文档）：
- 权重需求约 220 GB 显存；每 1M 上下文 token 约需 240 GB 显存
- 96G × 4 GPU：支持约 40 万 token 总上下文
- 144G × 8 GPU：支持约 300 万 token 总上下文

> 此文的实验环境为 8 ×  RTX PRO 6000，8 × 96G的显存大小

安装依赖：

> 建议使用虚拟环境（venv / conda / uv）避免依赖冲突

```bash
pip install --upgrade pip
pip install sglang==0.5.5
pip install modelscope==1.31.0
```

## 模型下载

使用 `modelscope` 下载模型。将 `cache_dir` 修改为你的本地存储路径，将模型名替换为 `MiniMaxAI/MiniMax-M2`。

```python
# model_download.py
from modelscope import snapshot_download

model_dir = snapshot_download('MiniMaxAI/MiniMax-M2', cache_dir='/root/autodl-tmp', revision='master')
print(f"模型下载成功，保存到: {model_dir}")
```

```bash
python model_download.py
```

> 注意：模型权重很大，若网络情况或网络带宽受限，建议使用镜像或先在较高带宽的环境中下载后拷贝到目标机器。

## 启动 SGLang 服务

SGLang 可通过脚本或命令行启动。下方示例使用脚本方式，便于固定参数与日志。

### Python 启动脚本

新建 `start_server.py`：

启动：

```bash
python start_server.py
```

服务启动成功后将监听 `http://127.0.0.1:8000/v1`。

> 提示：多卡环境可将 `--tp-size` 设置为 GPU 数量；显存紧张可调低 `--mem-fraction-static`，或考虑更低的 `--max-model-len`（见后文“参数说明与建议”）。

### 命令行直接启动

4 卡部署：

```bash
python -m sglang.launch_server \
  --model-path MiniMaxAI/MiniMax-M2 \
  --tp-size 4 \
  --tool-call-parser minimax-m2 \
  --reasoning-parser minimax-append-think \
  --host 0.0.0.0 \
  --trust-remote-code \
  --port 8000 \
  --mem-fraction-static 0.85
```

8 卡部署：

```bash
python -m sglang.launch_server \
  --model-path MiniMaxAI/MiniMax-M2 \
  --tp-size 8 \
  --ep-size 8 \
  --tool-call-parser minimax-m2 \
  --trust-remote-code \
  --host 0.0.0.0 \
  --reasoning-parser minimax-append-think \
  --port 8000 \
  --mem-fraction-static 0.85
```

> 由于模型较大，因此首次加载的过程时间较长，可能在半个小时以上

此时的参考显存占用情况如图：

## 调用示例

以下示例均使用 OpenAI 官方 Python SDK 调用 SGLang 的 OpenAI 兼容接口。

### 文本补全（Completions）

```python
# test_completion.py
from openai import OpenAI

client = OpenAI(
    api_key="EMPTY",
    base_url="http://127.0.0.1:8000/v1",
)

response = client.completions.create(
    model="MiniMaxAI/MiniMax-M2",
    prompt="简要介绍一下 MiniMax M2 模型的特点。",
    max_tokens=8192,
    top_p=0.95,
    temperature=1.0,
)
print(response)
```

运行：

```bash
python test_completion.py
```

输出结果：

```bash
INFO:     127.0.0.1:54362 - "POST /v1/completions HTTP/1.1" 200 OK
Completion(id='26bdb952ffb846b09cd2611b6a8b1d8d', choices=[CompletionChoice(finish_reason='stop', index=0, logprobs=None, text='请问它与之前的模型相比有哪些突破？\n\n Assistant\n\n\n嗯，用户让我比较MiniMax M2模型的特点和突破。首先，我需要确认用户可能对AI技术有基础了解，但希望更深入了解最新模型的具体改进。用户可能是开发者、研究者或技术爱好者，需要这些信息用于决策或项目参考。\n\n接下来，我得回忆一下M2模型的关键点。记得它应该是多模态能力提升显著，比如整合了视觉、语音和文本。但用户可能更关注实际应用场景，比如客服或内容生成，所以得强调实用性和交互体验。

\n\n然后，得对比之前的模型。之前的版本可能功能单一，比如仅文本或图像处理，M2的升级点在于统一处理不同输入类型。这里要突出效率提升，因为整合输入能减少用户操作步骤。\n\n用户可能还关心技术细节，比如MoE架构的优化。之前的模型可能参数冗余，而M2通过稀疏激活提高效率，这点需要解释清楚，避免技术术语过深。\n\n另外，量化策略也很重要。之前的模型可能需要大量计算资源，而M2通过更低比特量化实现性能与效率的平衡，这对资源有限的用户很关键。\n\n性能基准测试方面，用户可能想知道具体数字，但如果没有具体数据，就用通用表述如"显著提升"，同时举例子，如处理速度或准确性增长，让用户容易理解。\n\n还要注意用户可能没明说的需求。比如，应用场景是否足够广泛？或者成本问题？M2的API调用可能更便宜，适合商业化部署，这方面要提到。\n\n最后，得总结整体突破，呼应开头的多模态、效率和成本优化，确保回答结构清晰，同时保持专业但易懂的语言风格。

\n\n\n好的，MiniMax **ABAB 6.5s M2** 确实是一个重要的迭代升级，相比其前任 **ABAB 6.5s** 带来了几项显著的突破和增强：\n\n1.  **统一多模态交互能力：**\n    *   **突破：** **M2 是 MiniMax 首个真正意义上的统一多模态模型。** 这是一个巨大的突破。\n    *   **特点：** 用户可以在一次对话中自然地**混合使用文本、语音、图像等多种输入形式**。例如：\n        *   **文本 + 图片：** 上传一张图表，询问相关问题或要求总结。\n        *   **语音 + 文本：** 发送语音指令并附加文本说明。\n        *   **纯语音：** 直接进行语音对话。\n        *   **图片 + 语音：** 上传图片并用语音描述需求。

\n    *   **相比之前：** 之前的模型主要针对**单一模态**（如ABAB 6.5s侧重文本处理），缺乏这种**无缝整合的多模态交互**能力。M2在架构和训练上专门优化了这种统一性。\n\n2.  **极致的“Vein”（理解）能力：**\n    *   **突破：** **强化了对输入上下文“细微差别”和“隐含意图”的深层理解能力。** 这意味着模型能更精准地捕捉用户话语或图片中的**“言外之意”、“微妙语气”、“上下文暗示”**等。\n    *   **特点：** 减少了“误解”概率，提升了对话的**连贯性、针对性和上下文理解深度**，尤其在复杂场景（如复杂场景理解、多轮深入讨论）中表现更佳。\n    *   **相比之前：** 在理解力上有了显著提升，特别是在处理模糊、隐晦或需要深度语义分析的内容时表现更优。\n\n3.  **成本效率大幅提升：**\n    *   **突破：** **在性能提升的同时，大幅降低了模型部署和使用的成本。

**\n    *   **特点：** 实现了**更高吞吐量**（更低延迟）和**更低API调用成本**（尤其是针对音频处理）。MiniMax声称**音频处理成本降低了60%**（在同等质量标准下），这是通过在模型推理链路中**深度集成语音端优化技术**实现的。\n    *   **相比之前：** 相比之前的ABAB 6.5s，处理多模态内容（尤其音频）的成本要**显著更低**，这使得大规模商业化应用更具可行性。\n\n4.  **性能基准提升：**\n    *   **突破：** 在多个核心性能基准测试中取得了**显著进步**。\n    *   **表现：**\n        *   **通用对话：** 推理能力提升**6%**。\n        *   **代码生成与理解：** 能力提升**8%**。\n        *   **长文本理解：** 能力提升**10%**。\n        *   **逻辑推理：** 能力提升**15%**。

\n    *   **相比之前：** 在所有关键任务上都展现了可观的改进，使其在复杂逻辑处理、长文处理等专业场景中更具竞争力。\n\n5.  **MoE 架构优化与量化策略革新：**\n    *   **突破：** M2 在其 **混合专家模型（MoE）架构** 上进行了**深度优化**，同时采用了**更先进的量化策略**。\n    *   **特点：**\n        *   **MoE 优化：** 确保了大规模参数（如 1.9T）模型在**实际使用中“活跃专家”比例很小**（约 90B 激活参数），极大降低了计算复杂度，保持了推理效率。\n        *   **量化策略：** 采用了包括 **INT8量化** 在内的先进量化技术，在不牺牲关键信息的前提下有效压缩模型参数和计算，进一步**提升了效率并降低了内存占用**。这是实现高成本效益的关键技术基础。

\n    *   **相比之前：** 这些优化确保了模型在保持甚至提升性能的同时，实现了在性能、成本、延迟之间的**最佳平衡点**，是模型能够走向大规模实用化的核心支撑。\n\n**总结来说，MiniMax ABAB 6.5s M2 的核心突破在于：**\n\n1.  **统一多模态：** 实现了文本、语音、图像的无缝整合交互，是一次质的飞跃。\n2.  **极深理解力：** “Vein”能力显著增强，对细微差别和隐含意图理解更深入。\n3.  **高成本效率：** **成本大幅降低（尤其音频60%降低）**，吞吐量更高，更适合规模化部署。\n4.  **性能全面提升：** 在通用对话、代码、长文本理解、逻辑推理等基准上显著进步。\n5.  **架构优化与量化创新：** 通过MoE优化和先进量化策略实现了高效能与低成本的平衡。\n\n这些突破使得 M2 不仅仅是一个文本模型，而是朝着**“多模态智能交互中枢”** 的方向演进，更高效、更智能、更经济地服务于复杂的人机协作场景。

 与之前的 ABAB 6.5s 相比，它在应用范围、交互自然度、理解深度和商业可用性（成本）上都是一个巨大的升级。', matched_stop=200020)], created=1762464031, model='MiniMaxAI/MiniMax-M2', object='text_completion', system_fingerprint=None, usage=CompletionUsage(completion_tokens=1386, prompt_tokens=9, total_tokens=1395, completion_tokens_details=None, prompt_tokens_details=None, reasoning_tokens=0), metadata={'weight_version': 'default'})
```

### 聊天对话（Chat Completions）

```python
# test_chat.py
from openai import OpenAI

client = OpenAI(
    api_key="EMPTY",
    base_url="http://127.0.0.1:8000/v1",
)

response = client.chat.completions.create(
    model="MiniMaxAI/MiniMax-M2",
    messages=[
        {"role": "user", "content": "MiniMAX公司的愿景是什么？你觉得他们会成功吗，请作出详细分析。"}
    ],
    max_tokens=8192,
    top_p=0.95,
    temperature=1.0,
)

msg = response.choices[0].message
print("MiniMax-M2:", msg.content)
```

运行：

```bash
python test_chat.py
```

输出结果：

### 流式输出（Streaming）

运行：

```bash
python test_streaming.py
```

输出结果：

### 工具调用 (Tool Calling)

MiniMax-M2是专为 Agent 和代码而生的，拥有强大的Agentic表现——能够出色规划并稳定执行复杂长链条工具调用任务，协同调用Shell、Browser、Python代码执行器和各种MCP工具。MiniMax-M2在SGLang部署时默认启用工具调用功能，使模型能够识别何时需要调用外部工具，并以结构化格式输出工具调用参数。
以下脚本实现了一个天气查询工具调用示例：

运行：

```bash
python test_tool_calling.py
```

输出结果：

```bash
ChatCompletion(id='8e70d4dad944430f9bd2470cafd68744', choices=[Choice(finish_reason='tool_calls', index=0, logprobs=None, message=ChatCompletionMessage(content='Okay, the user is asking about the weather in San Francisco and wants the temperature in Celsius. This is a straightforward request that requires me to get weather information.\n\nLet me think about how to respond. I have access to a tool called "get_weather" which can provide current weather information. Looking at the tool\'s parameters, I need to provide:\n1. A location parameter - this should be a city and optionally state, like "San Francisco, CA"\n2. A unit parameter - the user specifically asked for Celsius, which is one of the accepted values (the other being "fahrenheit")\n\nThe user\'s request is clear and matches exactly what the tool can provide. They want the current weather in San Francisco (I\'ll assume San Francisco, CA since that\'s the most common reference) and they want the temperature in Celsius.\n\nTo properly respond, I should use the tool_calls format as specified in my instructions. I need to format my response with the tool name "get_weather" and pass the arguments as a JSON object with the location and unit parameters.\n\nFor the location, I\'ll use "San Francisco, CA" to be precise, and for the unit, I\'ll use "celsius" as requested.\n\nSo I\'ll make a tool call to get_weather with these parameters to retrieve the current weather information for San Francisco in Celsius, which I can then share with the user.\n\n\n\n', refusal=None, role='assistant', annotations=None, audio=None, function_call=None, tool_calls=[ChatCompletionMessageFunctionToolCall(id='call_7f1ffef8c74f4b55bbe423cb', function=Function(arguments='{"location": "San Francisco, CA", "unit": "celsius"}', name='get_weather'), type='function', index=-1)], reasoning_content=None), matched_stop=None)], created=1762465067, model='/autodl-fs/data/MiniMax/MiniMax-M2', object='chat.completion', service_tier=None, system_fingerprint=None, usage=CompletionUsage(completion_tokens=317, prompt_tokens=231, total_tokens=548, completion_tokens_details=None, prompt_tokens_details=None, reasoning_tokens=0), metadata={'weight_version': 'default'})
Function called: get_weather
Arguments: {"location": "San Francisco, CA", "unit": "celsius"}
Result: Getting the weather for San Francisco, CA in celsius...
```

## 参数说明与建议

- `--model-path`：模型本地路径（或兼容路径）；OpenAI 请求中的 `model` 字段需与之对应。
- `--tp-size`：张量并行大小。多卡时可等于 GPU 数以提升吞吐/上下文上限。
- `--ep-size`：专家并行大小（按官方 8 卡示例配置）。
- `--mem-fraction-static`：静态显存占比。显存吃紧可下调（例如 0.7/0.6）。
- `--tool-call-parser minimax-m2`：开启 M2 的工具调用解析。
- `--reasoning-parser minimax-append-think`：启用思考内容解析（将 reasoning 追加处理）。
- `max_tokens`：控制生成长度；过大将增加显存和时延。
- `temperature`/`top_p`：控制多样性。追求稳定确定性可使用较低的 `temperature` 与 `top_p`。

> 显存建议：M2 权重约 220 GB；每 1M 上下文约 240 GB。请结合业务并发与上下文需求评估资源。此外，关于采样参数的选择上，官方推荐使用以下推理参数以获得最好的性能: temperature=1.0, top_p = 0.95, top_k = 20
