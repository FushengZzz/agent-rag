# 2.text\_generation\_inference

### **1.简介**

Text Generation Inference（TGI）是 HuggingFace 推出的一个项目，作为支持 HuggingFace Inference API 和 Hugging Chat 上的LLM 推理的工具，旨在支持大型语言模型的优化推理。

### 2.**主要特性**

-   支持张量并行推理
-   支持传入请求 Continuous batching 以提高总吞吐量
-   使用 flash-attention 和 Paged Attention 在主流的模型架构上优化用于推理的 transformers 代码。**注意：并非所有模型都内置了对这些优化的支持**。
-   使用bitsandbytes(LLM.int8())和GPT-Q进行量化
-   内置服务评估，可以监控服务器负载并深入了解其性能
-   轻松运行自己的模型或使用任何 HuggingFace 仓库的模型
-   自定义提示生成：通过提供自定义提示来指导模型的输出，轻松生成文本
-   使用 Open Telemetry，Prometheus 指标进行分布式跟踪

### 3.**支持的模型**

-   [**BLOOM**](https://link.zhihu.com/?target=https://huggingface.co/bigscience/bloom "BLOOM")
-   [**FLAN-T5**](https://link.zhihu.com/?target=https://huggingface.co/google/flan-t5-xxl "FLAN-T5")
-   [**Galactica**](https://link.zhihu.com/?target=https://huggingface.co/facebook/galactica-120b "Galactica")
-   [**GPT-Neox**](https://link.zhihu.com/?

target=https://huggingface.co/EleutherAI/gpt-neox-20b "GPT-Neox")
-   [**Llama**](https://link.zhihu.com/?target=https://github.com/facebookresearch/llama "Llama")
-   [**OPT**](https://link.zhihu.com/?target=https://huggingface.co/facebook/opt-66b "OPT")
-   [**SantaCoder**](https://link.zhihu.com/?target=https://huggingface.co/bigcode/santacoder "SantaCoder")
-   [**Starcoder**](https://link.zhihu.com/?

target=https://huggingface.co/bigcode/starcoder "Starcoder")
-   [**Falcon 7B**](https://link.zhihu.com/?target=https://huggingface.co/tiiuae/falcon-7b "Falcon 7B")
-   [**Falcon 40B**](https://link.zhihu.com/?target=https://huggingface.co/tiiuae/falcon-40b "Falcon 40B")
-   [**MPT**](https://link.zhihu.com/?target=https://huggingface.co/mosaicml/mpt-30b "MPT")
-   [**Llama V2**](https://link.zhihu.com/?

target=https://huggingface.co/meta-llama "Llama V2")
-   [**Code Llama**](https://link.zhihu.com/?target=https://huggingface.co/codellama "Code Llama")

### 4.**适用场景**

依赖 HuggingFace 模型，并且不需要为核心模型增加多个adapter的场景。

### 5.项目架构

整个项目由三部分组成：

-   launcher
-   router
-   serve

Launcher、Router和Server（Python gRPC服务）都是服务的组成部分，它们各自承担不同的职责，共同提供一个完整的文本生成推理服务。以下是它们之间的关系：

-   **Launcher**：这是服务的启动器，它负责启动和运行服务。它可能会启动 Router，并设置好所有的路由规则。然后，它会监听指定的地址和端口，等待并处理来自客户端的连接。当接收到一个连接时，它会将连接转发给Router 进行处理。
-   **Router**：这是服务的中间件，它的主要职责是路由和调度请求。当客户端发送一个请求时，Router 会接收这个请求，然后根据请求的内容和当前的系统状态，决定将请求路由到哪个处理器进行处理。这个处理器可能是Server 中的一个 gRPC 方法。Router 的目的是有效地管理和调度系统资源，提高系统的并发处理能力和响应速度。
-   **Server（Python gRPC服务）**：这是服务的核心部分，它实现了文本生成推理的主要逻辑。

它提供了一些 gRPC 方法，如 Info、Health、ServiceDiscovery、ClearCache、FilterBatch、Prefill 和 Decode，这些方法用于处理客户端的请求，执行文本生成的推理任务，并返回结果。这个服务可能运行在一个单独的服务器上，独立于Launcher 和 Router。

#### 5.1 launcher 启动器

顾名思义，launcher 启动器，就是负责启动的程序，主要做以下工作：(在 launcher/src/main.rs 中)

1.  通过 serve 的命令下载模型，代码中执行的函数为： `download_convert_model(&args, running.clone())?;`
2.  启动 serve ，代码中执行的函数为： `spawn_shards(...)`
3.  启动 router，代码中执行的函数为：`spawn_webserver(args, shutdown.clone(), &shutdown_receiver)?;`

所以，router 和 serve 负责主要的逻辑处理与模型调用。在项目中有一个架构图，可以更加直观的认识到它们之间的关系，其架构如下图所示：

#### 5.2 router 路由

可以看到 router 这个 webserver 负责接收请求，然后放在 buffer 中，等收集到一定量的数据后，一个 batch 一个 batch 的以 rpc 的方式发送给 serve 的去处理。

对外暴露的 url 很少同时也很精简，只有四个：

1.  `/generate` : 一次性生成所有回答的 token
2.  `/generate_stream` ：流式的生成所回答的 token (就类似于 chatgpt 一样，一个字一个字的显现)
3.  `/metrics` ： 获取该服务的 `metrics` 信息。
4.  `/info` ：获取模型的相关信息

#### 5.3 serve

在图中，也可以看到，在每个卡上都启动了一个 serve，被叫做 shard，这也是 launcher 的作用之一，通过参数来决定 serve 启动的情况。

在 serve 端的代码，有两个命令行启动脚本（`serve/text_generation_server/cli.py`）：

```bash
# 下载模型权重的方法
@app.command()
def download_weights(
...
)
...

# 启动 serve 服务的方法
@app.command()
def serve(
...
)
...
