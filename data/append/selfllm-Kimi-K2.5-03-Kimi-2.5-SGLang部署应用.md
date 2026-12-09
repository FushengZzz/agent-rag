# 03-Kimi-2.5-SGLang部署应用

本教程旨在帮助学习者在本地环境上，利用 SGLang 框架高效部署最新的 **Kimi 2.5 (K2.5)** 模型。

## 本地部署的必要性

1.  **数据隐私与安全**：无需将敏感数据上传至云端，所有对话和处理均在本地内网完成，确保数据合规性。
2.  **极低延迟**：消除网络传输波动，满足高频实时交互或自动化 Agent 任务的性能需求。
3.  **长期成本优势**：对于吞吐量极大的业务，本地部署能节省昂贵的 API 调用费用。

## SGLang、vLLM 与 Ollama 的对比分析

**SGLang**是一种高性能本地部署框架，其支持企业级的高并发场景，其倾向于半精度（FP16），跨设备、分布式能力较强；**Ollama**则适合个人轻量化本地运行，适合单设备部署，其主要采用4-bit量化，精度损失较大；而**vLLM**则介于二者之间，是工业级本地部署框架，支持较高的吞吐量，一般采用8-bit量化，是经济和精度的折中选择。本教程我们采用SGLang框架对于Kimi-2.5进行本地部署。

## 实验环境

*   **硬件**：NVIDIA RTX PRO 6000 (96GB) × 8卡
*   **操作系统**：Ubuntu 22.04
*   **CUDA 版本**：12.8
*   **Python 版本**：3.12
*   **PyTorch 版本**：2.8.0

## 模型下载

使用 ModelScope 提供的工具进行高速下载，确保模型文件的完整性。

```python
from modelscope import snapshot_download

# 下载 Kimi-K2.5 模型
model_dir = snapshot_download(
    'moonshotai/Kimi-K2.5', 
    cache_dir='./kimi_models', 
    revision='master'
)

print(f"模型下载完成，存储路径为: {model_dir}")
```

## 虚拟环境配置与 SGLang 启动

### 虚拟环境准备
```bash
# 创建并激活环境，明确 python 版本和安装 pip， -y则跳过各种确认
conda create -n sglang python=3.12 pip -y
conda activate sglang

# 更新 pip 版本
python -m pip install --upgrade pip
```

### Tips：学术加速
在AutoDL中，如果下载源码缓慢，可使用以下加速指令：
*   **开启加速**：`source /etc/network_turbo`
*   **关闭加速**：`unset http_proxy; unset https_proxy`

### SGLang 与特定依赖安装
传统的 `pip install sglang` 可能会在处理 Kimi 2.5 时遇到兼容性问题，根据官方 [`deploy_guidance.md`](https://huggingface.co/moonshotai/Kimi-K2.5/blob/main/docs/deploy_guidance.md)，推荐采用源码安装及指定版本的 cudnn：

```bash
# 源码安装 SGLang
pip install "sglang @ git+https://github.com/sgl-project/sglang.git#subdirectory=python"

# 安装特定的 cudnn 版本以优化性能
pip install nvidia-cudnn-cu12==9.16.0.29
```

本教程也为大家准备了运行的环境镜像，点击[链接](https://codewithgpu.com/i/datawhalechina/self-llm/Kimi2.5-SGLang)进行创建AutoDL示例即可。

### 启动命令
```bash
# 请将 $MODEL_PATH 替换为您实际的文件夹路径
sglang serve --model-path /your/path/to/Kimi-K2.5 --tp 8 --trust-remote-code --tool-call-parser kimi_k2 --reasoning-parser kimi_k2
```

**参数详解：**
*   `--model-path`: 指向含有 `config.json` 和权重文件(`./bin`或者`./safetensors`)的文件夹。
*   `--tp 8`: 使用 8 张卡进行张量并行（Tensor Parallelism）。
*   `--trust-remote-code`: 信任并执行模型中的自定义代码。
*   `--tool-call-parser kimi_k2`: 针对 Kimi 的工具调用功能进行特定解析。
*   `--reasoning-parser kimi_k2`: 针对 Kimi 的逻辑推理输出进行特定解析。

启动的一些细节详见附录部分。

## 调用示例

> **注意**：启动服务的终端需保持开启，请打开一个新的终端运行以下脚本。

### 1. 聊天功能 (chat.py)
**场景**：适用于短指令、一次性任务，返回完整结果。

```python
import openai

client = openai.Client(
    base_url="http://127.0.0.1:30000/v1", 
    api_key="empty"
)

response = client.chat.completions.create(
    model="default",
    messages=[
        {"role": "user", "content": "你好 Kimi，请介绍一下你自己，并确认一下你现在的版本。"}
    ],
    temperature=0.7
)

print(f"Kimi 的回答：\n{response.choices[0].message.content}")
```

```
Kimi 的回答：
你好！我是 **Kimi**，由 **月之暗面科技有限公司**（Moonshot AI）开发的人工智能助手。

关于我目前的版本：**我现在运行的是 Kimi K2.5**（知识截止于 2025 年 1 月）。

作为一名 AI 助手，我能够：

- **多语言交流**：流利使用中文、英文等多种语言进行对话
- **长文本处理**：支持超长上下文窗口（最高可达 200 万字级别），能够阅读和分析长篇文档、论文、书籍等
- **文件理解**：可以解析 PDF、Word、图片等多种格式的文件内容
- **联网搜索**：获取最新信息（取决于当前功能配置）
- **代码与技术**：协助编程、调试、解释技术概念
- **创意与写作**：帮助撰写文章、润色文本、头脑风暴等

如果你有任何问题、需要分析文档、写代码，或者只是想聊聊天，随时告诉我！今天有什么我可以帮你的吗？
```

### 2. 流式输出 (stream.py)
**场景**：适用于长文本生成或交互式对话，提升用户感知速度（打字机效果）。核心区别在于设置 `stream=True`。

### 3.工具调用（use_tool.py）
Kimi 2.5 的工具调用机制（Function Calling）是主要是指其调用其它API的机制。一般情况下，要进行两次API调用：第一次是获取信息，但是并非自然语言查询，而是结构化的工具调用；第二次是将 API 的结果进行总结，给出最终的自然语言的回答。

以下以一个获取实时天气的[API](https://openweathermap.org/api)为例,看看Kimi2.5如何进行工具调用，其中API_key可以从链接中获取，注意API不要传到公开场合。

```
Kimi 规划: 函数 get_weather, 参数 {"location": "Baoji", "unit": "celsius"}
API 真实返回结果: {"location": "Baoji", "temperature": "-0.67", "unit": "celsius", "condition": "overcast clouds", "source": "OpenWeatherMap"}

✅ Kimi 的最终回答:
 In Baoji (宝鸡), it's currently **-0.7°C** with **overcast clouds**.

That's right around freezing, so it's quite chilly! Make sure to bundle up if you're heading out.
