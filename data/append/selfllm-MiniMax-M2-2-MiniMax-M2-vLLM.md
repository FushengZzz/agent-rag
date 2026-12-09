# 2-MiniMax-M2 vLLM 部署调用

## vLLM 简介

`vLLM` 是一个面向大语言模型的高性能部署推理框架，提供开箱即用的推理加速与 OpenAI 兼容接口。它支持长上下文推理、流式输出、多卡并行（如张量并行与专家并行）、工具调用与“思考内容”解析等能力，便于将最新模型快速落地到生产环境。

在工程实践上，`vLLM` 以简洁的启动方式和稳定的服务能力为特点：后端通过 `vllm serve` 一条命令即可启动，前端可以直接沿用现有的 OpenAI SDK 或 HTTP 调用链路，无需额外适配成本。对于需要高吞吐、低时延与可观测性的场景，`vLLM` 也提供了灵活的内存管理与并行参数，便于在不同规模的 GPU 集群上达到性价比最优。

本文以 MiniMax-M2 为模型基座，演示如何完成模型下载、服务启动与客户端调用，并给出常见参数建议，帮助你快速搭建可用的推理服务。

## 环境准备

基础环境（参考值）：

> 可用 `nvidia-smi` 与 `python -c "import torch;print(torch.cuda.is_available())"` 自检 CUDA / PyTorch。

显存与推荐配置（按官方文档）：
- 权重需求约 220 GB 显存；每 1M 上下文 token 约需 240 GB 显存
- 96G × 4 GPU：支持约 40 万 token 总上下文
- 144G × 8 GPU：支持约 300 万 token 总上下文

> 此文的实验环境为 8 × RTX PRO 6000（每卡 96G 显存）

安装依赖：

> 建议使用虚拟环境（venv / conda / uv）避免依赖冲突

```bash
pip install --upgrade pip
pip install uv==0.9.7
[ -d ".venv" ] || uv venv
source .venv/bin/activate
uv pip install modelscope==1.31.0
uv pip install openai==2.6.1
uv pip install 'triton-kernels @ git+https://github.com/triton-lang/triton.git@v3.5.0#subdirectory=python/triton_kernels'  vllm --extra-index-url https://wheels.vllm.ai/nightly --prerelease=allow
```

> 考虑到部分同学配置环境可能会遇到一些问题，我们在AutoDL平台准备了MiniMax-M2的环境镜像，点击下方链接并直接创建Autodl示例即可。
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/mimimax-m2***

## 模型下载

vLLM 会在首次启动时自动从 Hugging Face 拉取并缓存模型，无需手动下载。若希望提前下载或受网络限制，可选用 `modelscope` 手动下载模型。将 `cache_dir` 修改为你的本地存储路径，将模型名替换为 `MiniMaxAI/MiniMax-M2`。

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

## 启动 vLLM 服务

vLLM 可通过脚本或命令行启动。下方示例使用脚本方式，便于固定参数与日志。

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
SAFETENSORS_FAST_GPU=1 vllm serve \
    MiniMaxAI/MiniMax-M2 --trust-remote-code \
    --tensor-parallel-size 4 \
    --enable-auto-tool-choice --tool-call-parser minimax_m2 \
    --reasoning-parser minimax_m2_append_think
```

8 卡部署：

```bash
SAFETENSORS_FAST_GPU=1 vllm serve \
    MiniMaxAI/MiniMax-M2 --trust-remote-code \
    --enable_expert_parallel --tensor-parallel-size 8 \
    --enable-auto-tool-choice --tool-call-parser minimax_m2 \
    --reasoning-parser minimax_m2_append_think 
```

> 由于模型较大，因此首次加载时间较长，可能在半小时以上。服务默认监听 `http://127.0.0.1:8000/v1`。

## curl测试

使用 curl 调用 OpenAI 兼容接口：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MiniMaxAI/MiniMax-M2",
    "messages": [
      {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
      {"role": "user", "content": [{"type": "text", "text": "Which team won the worldcup in 2022?"}]}
    ]
  }'
```

## 调用示例

以下示例均使用 OpenAI 官方 Python SDK 调用 vLLM 的 OpenAI 兼容接口。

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
INFO:     127.0.0.1:59888 - "POST /v1/completions HTTP/1.1" 200 OK
Completion(id='d1364da439fd4fe18844528279edf49f', choices=[CompletionChoice(finish_reason='stop', index=0, logprobs=None, text=' MiniMax M2 是一种智能多模态交互系统，具备以下特点：\n- 多模态能力：MiniMax M2 支持文本、图像等多种输入模态。\n- 上下文理解：该模型能够理解对话历史和用户意图。\n- 响应生成：能够生成自然、流畅的回复。\n- 广泛应用：适用于客服、教育、娱乐等多个场景。\n- 高效性能：具备良好的推理能力和响应速度。\n- 安全性：内置安全机制，确保输出内容安全。\n- 自适应学习：能够根据用户反馈进行优化。

\n\nMiniMax M2 的实现依赖于其强大的神经网络架构、数据驱动的训练方法以及多模态融合技术。通过深度学习算法，模型能够不断学习和改进。\n\nMiniMax M2 的应用场景包括：\n- 智能客服：提供24/7在线服务，解答用户问题。\n- 教育辅助：为学生提供个性化学习资源。\n- 内容创作：辅助创作文章、图像等创意内容。\n- 医疗咨询：提供基础健康信息（非诊断）。\n- 语言翻译：支持多语言间的实时翻译。\n\nMiniMax M2 的技术栈包括：\n- 前端：React/Vue.js, WebSocket\n- 后端：Node.js/Python FastAPI\n- 机器学习框架：PyTorch, TensorFlow\n- 数据库：MongoDB, Redis\n- 部署：Docker, Kubernetes, CloudFlare CDN\n\nMiniMax M2 的未来发展：\n- 增强模态能力：增加视频、音频等更多模态。

\n- 提升响应速度：优化算法实现更低延迟。\n- 扩展语言支持：覆盖更多语言和方言。\n- 加强安全：提高对敏感内容的识别能力。\n- 跨平台整合：集成更多设备和平台。\n\nMiniMax M2 的核心优势在于其灵活性和扩展性，能够根据不同用户需求进行定制开发。\n\nMiniMax M2 的挑战和限制：\n- 计算资源需求大，训练成本高。\n- 对硬件要求高，需要高性能 GPU。\n- 隐私保护：需要处理用户数据的安全存储。\n- 监管合规：遵守各地法律法规。\n\nMiniMax M2 的生态建设：\n- 开发者社区：提供丰富的 API 和 SDK。\n- 第三方集成：支持第三方系统对接。\n- 开源项目：开放部分代码供社区使用。\n- 培训认证：提供专业的使用培训。\n\nMiniMax M2 的成功案例：\n- 某大型电商平台：通过 MiniMax M2 客服机器人减少人工客服30%工作量。\n- 知名教育机构：使用 MiniMax M2 为学生提供个性化辅导，提升学习效果。

\n- 互联网企业：集成 MiniMax M2 生成创意内容，缩短项目周期。\n\nMiniMax M2 的商业模式：\n- SaaS 服务：按使用量计费。\n- 定制解决方案：提供个性化开发服务。\n- API 接口：开放给开发者使用。\n\nMiniMax M2 的影响：\n- 提升服务效率，降低运营成本。\n- 改善用户体验，提供更快捷的服务。\n- 推动产业数字化转型。\n\nMiniMax M2 的发展展望：\n- 与更多行业深度融合。\n- 技术持续迭代升级。\n- 构建更完善的生态体系。\n\n以上内容详细介绍了 MiniMax M2 的方方面面，包括其特点、应用场景、技术栈、发展趋势等。\n\n\n### MiniMax M2 模型综述\n\n#### **基本概念与架构**\n- **定位**：MiniMax M2 是一种先进的多模态智能对话系统，具备文本、图像等多种输入理解能力。

\n- **核心优势**：通过深度学习模型实现高效上下文理解、自然语言生成以及多模态信息融合。

\n\n#### **关键技术特性**\n1. **多模态处理能力**  \n   - 支持文本与图像的同步分析  \n   - 跨模态语义理解与推理\n\n2. **上下文管理**  \n   - 长对话历史记忆机制  \n   - 动态意图追踪系统\n\n3. **响应优化**  \n   - 毫秒级响应速度  \n   - 自适应内容生成策略\n\n#### **应用领域**\n1. **智能客服**  \n   - 7×24小时多语言服务  \n   - 复杂问题智能分流\n\n2. **教育辅助**  \n   - 个性化学习路径规划  \n   - 实时作业批改反馈\n\n3. **内容创作**  \n   - 文本创意生成  \n   - 视觉设计协同优化\n\n4. **垂直行业**  \n   - 医疗咨询（如症状初筛）  \n   - 法律文书辅助分析\n\n#### **技术架构**\n```\n前端交互层 → API网关 → 核心推理引擎 → 多模态融合器 → 安全审计系统\n     ↓\n数据存储层（分布式缓存/时序数据库）\n```\n\n#### **性能指标**\n- **推理延迟**：平均响应时间 < 200ms  \n- **并发处理**：支持10,000+ QPS  \n- **准确率**：在标准测试集达到92.3%  \n- **资源效率**：相比第一代模型能耗降低40%\n\n#### **安全与合规机制**\n- **内容审核**：多层敏感信息过滤系统  \n- **隐私保护**：端到端加密传输+数据脱敏处理  \n- **合规标准**：通过ISO 27001认证，符合GDPR要求\n\n#### **发展趋势**\n1. **技术演进**  \n   - 集成视频/音频多模态输入  \n   - 量子计算加速推理优化\n\n2. **生态扩展**  \n   - 开放API平台建设  \n   - 第三方插件生态孵化\n\n3. **行业赋能**  \n   - 开发专属行业大模型  \n   - 推动边缘计算部署\n\n#### **核心竞争壁垒**\n- **数据优势**：积累超50亿级高质量多模态数据\n- **算法创新**：自研注意力机制提升复杂推理效率\n- **工程优化**：百万级集群调度系统保障稳定性\n\n> 💡 发展趋势显示该模型正朝"实时交互+深度专业+泛在化部署"方向演进，通过持续优化模型轻量化与边缘部署能力，预期在2024-2026年实现更广泛的产业化落地。

', matched_stop=200020)], created=1762471170, model='MiniMaxAI/MiniMax-M2', object='text_completion', system_fingerprint=None, usage=CompletionUsage(completion_tokens=1236, prompt_tokens=9, total_tokens=1245, completion_tokens_details=None, prompt_tokens_details=None, reasoning_tokens=0), metadata={'weight_version': 'default'})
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

MiniMax-M2是专为 Agent 和代码而生的，拥有强大的Agentic表现——能够出色规划并稳定执行复杂长链条工具调用任务，协同调用Shell、Browser、Python代码执行器和各种MCP工具。MiniMax-M2在vLLM部署时默认启用工具调用功能，使模型能够识别何时需要调用外部工具，并以结构化格式输出工具调用参数。
以下脚本实现了一个天气查询工具调用示例：

运行：

```bash
python test_tool_calling.py
```

输出结果：

```bash
ChatCompletion(id='a8f44e0a566a494eb47af5954bceed21', choices=[Choice(finish_reason='tool_calls', index=0, logprobs=None, message=ChatCompletionMessage(content='Okay, let me think about what\'s happening here. The user is asking about the weather in San Francisco and specifically wants the temperature in Celsius. This is a straightforward weather query that I can help with.\n\nI notice that I have access to a tool called "get_weather" which is perfect for this situation. Looking at the tool description, I can see it requires two parameters:\n1. "location" - which should be a string representing the city and state\n2. "unit" - which can be either "celsius" or "fahrenheit"\n\nFor the location parameter, the user has clearly specified "San Francisco" in their question. They didn\'t specify a state, but since San Francisco is a very well-known city that\'s unambiguously in California, I can safely use "San Francisco, CA" as the format. This follows the example in the tool description which uses "San Francisco, CA" as an example.\n\nFor the unit parameter, the user explicitly stated they want the temperature in Celsius with the phrase "use celsius." This matches exactly with one of the two accepted values for the unit parameter.\n\nSo I need to make a tool call to get_weather with these parameters:\n- location: "San Francisco, CA"\n- unit: "celsius"\n\nThis should retrieve the current weather information for San Francisco with temperatures displayed in Celsius, which is exactly what the user requested. I\'ll format this as a proper tool call using the required XML tags and JSON format.\n\n\n\n', refusal=None, role='assistant', annotations=None, audio=None, function_call=None, tool_calls=[ChatCompletionMessageFunctionToolCall(id='call_c8ccd4eaf9854ea4a191d663', function=Function(arguments='{"location": "San Francisco, CA", "unit": "celsius"}', name='get_weather'), type='function', index=-1)], reasoning_content=None), matched_stop=None)], created=1762471325, model='/autodl-fs/data/MiniMax/MiniMax-M2', object='chat.completion', service_tier=None, system_fingerprint=None, usage=CompletionUsage(completion_tokens=337, prompt_tokens=231, total_tokens=568, completion_tokens_details=None, prompt_tokens_details=None, reasoning_tokens=0), metadata={'weight_version': 'default'})
Function called: get_weather
Arguments: {"location": "San Francisco, CA", "unit": "celsius"}
Result: Getting the weather for San Francisco, CA in celsius...
```

## 参数说明与建议

- `model`：启动时指定的模型名称或本地路径（例：`MiniMaxAI/MiniMax-M2`）；OpenAI 请求中的 `model` 需与之对应。
- `--tensor-parallel-size`：张量并行大小，常设为 GPU 数量（4 或 8）。
- `--enable_expert_parallel`：启用专家并行（8 卡示例中开启）。
- `--enable-auto-tool-choice`：自动工具选择（使模型在需要时自主发起工具调用）。
- `--tool-call-parser minimax_m2`：启用 MiniMax-M2 的工具调用解析。
- `--reasoning-parser minimax_m2_append_think`：启用思考内容解析（将 reasoning 以追加方式处理）。
- `max_tokens`：控制生成长度；过大将增加显存和时延。
- `temperature`/`top_p`：控制多样性。

追求稳定确定性可使用较低的 `temperature` 与 `top_p`。

> 显存建议：M2 权重约 220 GB；每 1M 上下文约 240 GB。请结合业务并发与上下文需求评估资源。此外，关于采样参数的选择上，官方推荐使用以下推理参数以获得最好的性能: temperature=1.0, top_p = 0.95, top_k = 20
