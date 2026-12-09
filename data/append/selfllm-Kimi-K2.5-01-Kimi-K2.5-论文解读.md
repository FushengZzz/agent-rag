# Kimi-K2.5 论文解读

Kimi-K2.5 是一个**开源的**，**原生多模态**的 **agentic model**。正如 Kimi-K2.5 在发布时所引用的那句话 “The soul never thinks without a mental image” 一样，多模态能力对于实现更强大的智能至关重要。因此，接下来将围绕**多模态**和**智能体**两个关键词对于 Kimi-K2.5 的技术报告进行解读。先附上一个简易目录。

- [图文联合优化（Joint Optimization of Text and Vision）](#图文联合优化joint-optimization-of-text-and-vision)
    - [原生多模态预训练](#原生多模态预训练)
    - [零视觉 SFT](#零视觉-sft)
    - [多模态联合强化学习](#多模态联合强化学习)
- [智能体集群（Agent Swarm）](#智能体集群agent-swarm)
    - [并行智能体强化学习（PARL）](#并行智能体强化学习parl)
- [Kimi-K2.5 架构与训练](#kimi-k25-架构与训练)
    - [MoonViT 3D 压缩策略](#moonvit-3d-压缩策略)
    - [训练策略](#训练策略)

## 图文联合优化（Joint Optimization of Text and Vision）

> K2.5 emphasizes the joint optimization of text and vision so that two modalities enhance each other. 
>
> K2.5 强调文本模态与视觉模态的联合优化，使两种模态互相增强。

在预训练方面，不同于之前的方法（在靠后的训练阶段，才给文本模型加入视觉 token），Kimi-K2.5 **在训练早期就以较低比例混入了视觉数据**。

在架构方面，Kimi-K2.5 使用了 MoonViT-3D。为了理解视频，还引入了一种轻量化的 3D ViT 压缩策略。即，连续的4帧视为一组，经过相同的 MoonViT 处理后，并在时间维度对 patch 进行平均。

在后训练方面，Kimi-K2.5 采用了**零视觉 SFT**，即**仅使用文本数据激活模型的视觉推理和工具调用能力**。此外，Kimi-K2.5 还在文本和视觉任务上应用了联合强化学习。**视觉任务上的强化学习不仅不会损害文本能力，反而会提升。同时，文本任务上的强化学习也会促进视觉能力。**

### 原生多模态预训练

先前的方法会在训练后期以较高比例（比如大于50%）混入视觉数据，**将视觉能力进行事后追加**。

但是，经过实验，**早期以较低比例混入视觉数据可以得到更好的效果**，这有助于模型获得较为均衡的多模态表征。

### 零视觉 SFT

为了让预训练的 VLM 获得基于视觉的工具调用能力，Kimi-K2.5 **仅使用文本数据来进行 SFT**，作为后续视觉强化学习的冷启动。所有的图片操作均通过 IPython 进行代理。

这种**零视觉 SFT**训练，激活了模型多种推理行为。包括物体大小估计（通过二值化和计数），并泛化到各种视觉定位任务（物体定位、计数和 OCR）。

此外，实验说明，视觉-文本 SFT 的效果不如仅文本 SFT，这可能是因为缺少高质量的视觉数据。

### 多模态联合强化学习

由于零视觉 SFT，视觉输入有时候会被忽略。因此，在视觉理解任务上采用了基于结果的强化学习。主要分为三类：**视觉定位与计数**、**图表与文档理解**、**依赖视觉的 STEM** （数学、科学等）任务。

根据下表实验结果，**基于结果的视觉强化学习对于文本能力的强化也起到了作用**。视觉强化学习增强校准了需要结构化信息提取的领域，就像是减少了视觉基础推理（技术、OCR）的查询的不确定性。**视觉强化学习可以增强文本推理能力，而不是降低语言能力。**

因此，Kimi-K2.5 采用了多模态联合强化学习，不再按照输入模态组织，而是按照能力（知识、推理、代码、agent）来组织 RL。同时，生成式奖励模型（Generative Reward Model）打破了模态的障碍。

## 智能体集群（Agent Swarm）

> The limited capacity of a single agent working through each step one by one can lead to the exhaustion of practical
reasoning depth and tool-call budgets, ultimately hindering the system’s ability to handle more complex scenarios.
> 
> 单个智能体依次逐步执行任务的有限能力，可能导致实际推理深度和工具调用配额的耗尽，最终阻碍系统处理更复杂场景的能力。

Agent Swarm 可谓是 Kimi-K2.5 引入的最有趣的内容。正如技术报告中所说，K2.5 不是将任务执行视为推理链，也不是预定义的并行化启发式方法，而是通过**动态任务分解，子 agent 实例化和并行任务调度来启动智能体的集群**。如下图所示，智能体集群由一个超级智能体 Orchestrator 通过调用 `create_subagent` 实现子 agent 的创建以及任务的拆分与分发。

### 并行智能体强化学习（PARL）

为了实现“何时并行，如何并行”，Kimi-K2.5 采用了 RL 的方法来进行探索学习。具体地，强化学习过程中的 reward 设计为：

$r_{\text{PARL}}(x, y) = \lambda_1 r_{\text{parallel}} + \lambda_2 r_{\text{finish}} + r_{\text{perf}}(x, y)$

其中， $x$ 是任务， $y$ 是解法。奖励函数的三部分分别评估了：并行度、子任务完成率，任务 $x$ 的完成表现。

并行度奖励虽然鼓励模型生成更加并行化的任务拆分，但也引入了**生成无效子 agent 来骗取并行度**的 reward hacking 嫌疑。但是子任务完成率一项通过关注子 agent 有没有把事情做完来避免虚假并行。

为了衡量并行智能体的计算开销，类比于图中的关键路径，关键步骤（Critical Steps）被提出。定义为：

图中的关键路径

```mermaid
graph LR
    A --3--> B
    A --5--> C
    B --7--> D
    C --1--> D
    D --2--> E
def tpool_patch_merger(
        x: torch.Tensor,
        grid_thws: torch.Tensor,
        merge_kernel_size: tuple[int, int] = (2, 2),
) -> list[torch.Tensor]:
    d_model = x.size(-1)

outputs = []
    pre_sum = 0
    for t, h, w in grid_thws.tolist():
        # Get the current sequence
        seq = x[pre_sum:pre_sum + t * h * w]
        # Reshape along self.merge_kernel_size and concat to the last dimension
        kernel_height, kernel_width = merge_kernel_size
        new_height, new_width = h // kernel_height, w // kernel_width
        reshaped_seq = seq.view(t, new_height, kernel_height, new_width,
                                kernel_width, d_model)
        reshaped_seq = reshaped_seq.permute(0, 1,
                                            3, 2, 4, 5).contiguous().mean(
                                                dim=0)  # temporal pooling
        padded_seq = reshaped_seq.view(new_height * new_width,
                                       kernel_height * kernel_width, -1)
        outputs.append(padded_seq)
        pre_sum += t * h * w

return outputs
