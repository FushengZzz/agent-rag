# deepspeed介绍

## 1.为什么需要Deepspeed

-   分布式计算环境中，主节点负责协调其他节点和进程的工作
-   pytorch官方提供的分布式训练工具Accelerate只支持nvlink，而T4，3090这类显卡是PIX ，检测方式：nvidia-smi topo -m；deepspeed支持更大规模的模型训练
-   混合精度训练
-   ZeRO可以减少内存占用，优化大模型训练，将模型参数分成了三个部分：Optimizer States、Gradient 和 Model Parameter。在使用 ZeRO 进行分布式训练时，可以选择 ZeRO-Offload 和 ZeRO-Stage3 等不同的优化技术。

大模型（LLM）在训练时往往需要大量内存来存储中间激活、权重等参数，百亿模型甚至无法在单个 GPU上进行训练，使得模型训练在某些情况下非常低效和不可能。这就需要进行多卡，或者多节点分布式训练。

在大规模深度学习[模型训练](https://so.csdn.net/so/search?q=模型训练\&spm=1001.2101.3001.7020 "模型训练")中有个主要范式：

-   数据并行
-   模型并行

目前训练超大规模语言模型技术路线：GPU + PyTorch + Megatron-LM + DeepSpeed

DeepSpeed是由Microsoft提供的分布式训练工具，旨**在支持更大规模的模型和提供更多的优化策略和工具**。与其他框架相比，**DeepSpeed支持更大规模的模型和提供更多的优化策略和工具。其中，主要优势在于支持更大规模的模型、提供了更多的优化策略和工具（例如 ZeRO 和 Offload 等）**

-   **用 3D 并行化实现万亿参数模型训练**\*\*：\*\*  DeepSpeed 实现了三种并行方法的灵活组合：ZeRO 支持的数据并行，流水线并行和张量切片模型并行。3D 并行性适应了不同工作负载的需求，以支持具有**万亿**参数的**超大型模型**，同时实现了近乎完美的显存扩展性和吞吐量扩展效率。此外，其提高的通信效率使用户可以在网络带宽有限的常规群集上以 2-7 倍的速度训练有数十亿参数的模型。
-   **ZeRO-Offload 使 GPU 单卡能够训练 10 倍大的模型**\*\*：\*\*  为了同时利用 CPU 和 GPU 内存来训练大型模型，我们扩展了 ZeRO-2。我们的用户在使用带有**单张英伟达 V100 GPU** 的机器时，可以在不耗尽显存的情况下运行**多达 130 亿个参数的模型**，模型规模扩展至现有方法的10倍，并保持有竞争力的吞吐量。此功能使数十亿参数的模型训练更加大众化，，并为许多深度学习从业人员打开了一扇探索更大更好的模型的窗户。

-   **通过 DeepSpeed Sparse Attention 用6倍速度执行10倍长的序列**\*\*：\*\*  DeepSpeed提供了稀疏 attention kernel ——一种工具性技术，可支持长序列的模型输入，包括文本输入，图像输入和语音输入。与经典的稠密 Transformer 相比，它支持的**输入序列长一个数量级**，并在保持相当的精度下获得最高 6 倍的执行速度提升。它还比最新的稀疏实现快 1.5–3 倍。此外，我们的稀疏 kernel 灵活支持稀疏格式，使用户能够通过自定义稀疏结构进行创新。
-   **1 比特 Adam 减少 5 倍通信量**\*\*：\*\*  Adam 是一个在大规模深度学习模型训练场景下的有效的（也许是最广为应用的）优化器。然而，它与通信效率优化算法往往不兼容。因此，在跨设备进行分布式扩展时，通信开销可能成为瓶颈。我们推出了一种 1 比特 Adam 新算法，以及其高效实现。

该算法**最多可减少 5 倍通信量**，同时实现了与Adam相似的收敛率。在通信受限的场景下，我们观察到分布式训练速度提升了 3.5 倍，这使得该算法可以扩展到不同类型的 GPU 群集和网络环境。

### **1.1  基本概念**

-   在分布式计算环境中，需要理解几个非常基础的概念：`节点编号`、`全局进程编号`、`局部进程编号`、`全局总进程数和主节点`。其中，主节点负责协调所有其他节点和进程的工作，因此是整个系统的关键部分。
-   DeepSpeed 还提供了 mpi、gloo 和 nccl 等通信策略，可以根据具体情况进行选择和配置。在使用 DeepSpeed 进行分布式训练时，可以根据具体情况选择合适的通信库，例如在 CPU 集群上进行分布式训练，可以选择 mpi 和 gloo；如果是在 GPU 上进行分布式训练，可以选择 nccl。
-   `ZeRO`（Zero Redundancy Optimizer）是**一种用于大规模训练优化的技术，主要是用来减少内存占用**。ZeRO 将模型参数分成了三个部分：Optimizer States、Gradient 和 Model Parameter。

在使用 ZeRO 进行分布式训练时，可以选择 ZeRO-Offload 和 ZeRO-Stage3 等不同的优化技术。
-   **混合精度训练**是指在训练过程中同时使用FP16（半精度浮点数）和FP32（单精度浮点数）两种精度的技术。使用FP16可以大大减少内存占用，从而可以训练更大规模的模型。在使用混合精度训练时，需要使用一些技术来解决可能出现的梯度消失和模型不稳定的问题，例如动态精度缩放和混合精度优化器等。
-   结合使用huggingface和deepspeed

在分布式计算环境中，有几个非常基础的概念需要理解：

-   **节点编号（node\_rank）**：分配给系统中每个节点的唯一标识符，用于区分不同计算机之间的通信。
-   **全局进程编号（rank）**：分配给整个系统中的每个进程的唯一标识符，用于区分不同进程之间的通信。
-   **局部进程编号（local\_rank）**：分配给单个节点内的每个进程的唯一标识符，用于区分同一节点内的不同进程之间的通信。
-   **全局总进程数（word\_size）**：在整个系统中运行的所有进程的总数，用于确定可以并行完成多少工作以及需要完成任务所需的资源数量。
-   **主节点（master\_ip+master\_port）**：在分布式计算环境中，主节点负责协调所有其他节点和进程的工作，为了确定主节点，我们需要知道它的IP地址和端口号。主节点还负责监控系统状态、处理任务分配和结果汇总等任务，因此是整个系统的关键部分。

### **1.2 通信策略**

deepspeed 还提供了 mpi、gloo 和 nccl 等通信策略，可以根据具体情况进行选择和配置。

-   `mpi`是一种跨节点通信库，常用于 CPU 集群上的分布式训练；
-   `gloo` 是一种高性能的分布式训练框架，支持 CPU 和 GPU 上的分布式训练；
-   `nccl` 是 NVIDIA 提供的 GPU 专用通信库，被广泛应用于 GPU 上的分布式训练。

在使用 DeepSpeed 进行分布式训练时，可以根据具体情况选择合适的通信库。通常情况下，如果是在 CPU 集群上进行分布式训练，可以选择 mpi 和 gloo；如果是在 GPU 上进行分布式训练，可以选择 nccl。

```bash
export CUDA_LAUNCH_BLOCKING=1
pip install deepspeed

```

1.  在训练脚本中导入 DeepSpeed 模块：
2.  在训练脚本中导入 Trainer 模块：
3.  创建 Trainer 对象，将模型、训练数据集、优化器等参数传入：

```python
import deepspeed

from transformers import Trainer

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    data_collator=data_collator,
    optimizer=optimizer,
)
trainer.train()
```

1.  使用 DeepSpeed 命令行工具运行训练脚本（单机）：

```bash
deepspeed --num_gpus=8 train.py

```

其中，`--num_gpus` 表示使用的 GPU 数量。

多节点：

```bash
deepspeed  --hostfile=hostfile  --master_port 60000 --include="node1:0,1,2,3@node2:0,1,2,3" run.py \
--deepspeed ds_config.json
```

**hostfile**

增加hostfile文件，填写host的相应的gpu数量(slots=4代表有4个gpu)

```bash
node1_ip slots=4
node2_ip slots=4
```

include参数，指定机器和gpu,如下代表使用host1机器的3号和host2的2、3号gpu

**ds\_config.json**

### 4.2 训练实战介绍

#### （1）预处理和Json文件

首先是利用huggingface的datasets.map对数据集的样本自定义操作；transformers可以通过trainer集成deepspeed功能，这种用法需要提供配置文件，如下面的deepspeed配置文件ds\_config.json文件。关于这个config具体配置可参考文档。 &#x20;

这里用的FLAN-T5模型；启动deepspeed：deepspeed --include=localhost:1,2 [train.py](http://train.py "train.py")，启动前两张显卡；注意使用ZeRO3需要有足够的内存 &#x20;

如果不使用trianer来集成deepspeed，from\_pretrained和 from\_config这样的核心功能应该包含DeepSpeed中的重要部分，例如zero。初始化Zero的时候应该为stage3或者更高。参考文档。 &#x20;

#### （2）训练代码

-   数据：samsum数据集
-   模型：google/flan-t5-xxl大模型

加速训练方法：量化[工具包](https://so.csdn.net/so/search?q=工具包\&spm=1001.2101.3001.7020 "工具包")bitsandbytes、deepspeed（先读torch.distributed和ColossalAI在搞）、llama.cpp量化模型

### 4.3 deepspeed加速Bloom lora微调

#### （1）配置文件

#### （2）训练代码

-   数据：使用BELLE提供的100万条指令微调数据
-   模型：bloomz-7b1-mt模型

`deepspeed --include=localhost:0,1,2,3 train.py`启动

[【LLM】DeepSpeed分布式训练框架\_山顶夕景的博客-CSDN博客](https://blog.csdn.net/qq_35812205/article/details/131607096 "【LLM】DeepSpeed分布式训练框架_山顶夕景的博客-CSDN博客")
