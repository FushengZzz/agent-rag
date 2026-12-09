# 03-GLM-4.7-Flash-Lora微调及Docker镜像

本节我们简要介绍如何基于 transformers、peft 等框架，对 GLM-4.7-Flash模型进行 Lora 微调。Lora 是一种高效微调方法，深入了解其原理可参见博客：[知乎|深入浅出 Lora](https://zhuanlan.zhihu.com/p/650197598)。

## 环境准备

```

ubuntu 22.04

python 3.12

cuda 12.8

pytorch 2.8.0

```

## 环境配置

在完成基本环境配置和本地模型部署的情况下，你还需要安装一些第三方库，可以使用以下命令：

这个教程会在同目录下给大家提供一个 [notebook](https://github.com/datawhalechina/self-llm/blob/master/models/GLM-4.7-Flash/03-GLM-4.7-Flash-Lora.ipynb) 文件，来让大家更好的学习。

考虑到部分同学配置环境可能会遇到一些问题，我们在 ucloud 平台准备了 GLM-4.7-Flash-Lora的环境镜像，点击下方链接并直接创建 ucloud 示例即可。

https://www.codewithgpu.com/i/datawhalechina/self-llm/GLM-4.7-Flash-Lora

## 模型下载

```

from modelscope import snapshot_download

model_dir = snapshot_download('ZhipuAI/GLM-4.7-Flash', cache_dir='your_model_dir', revision='master')

```

## 数据集构建

对大语言模型进行 `supervised-finetuning`（`sft`，有监督微调）的数据格式如下：

```json

{

"instruction": "回答以下用户问题，仅输出答案。",

"input": "1+1等于几?",

"output": "2"

}

```

其中，`instruction` 是用户指令，告知模型其需要完成的任务；`input` 是用户输入，是完成用户指令所必须的输入内容；`output` 是模型应该给出的输出。

有监督微调的目标是让模型具备理解并遵循用户指令的能力。因此，在构建数据集时，我们应针对我们的目标任务，针对性构建数据。比如，如果我们的目标是通过大量人物的对话数据微调得到一个能够 role-play 甄嬛对话风格的模型，因此在该场景下的数据示例如下：

```json

{

"instruction": "你父亲是谁？",

"input": "",

"output": "家父是大理寺少卿甄远道。"

}

```

所有的示例微调数据集位于 [/dataset](../../dataset/huanhuan.json)

## 数据准备

`LoRA`（`Low-Rank Adaptation`）训练的数据是需要经过格式化、编码之后再输入给模型进行训练的，我们需要先将输入文本编码为 `input_ids`，将输出文本编码为 `labels`，编码之后的结果是向量。我们首先定义一个预处理函数，这个函数用于对每一个样本，同时编码其输入、输出文本并返回一个编码后的字典：

下面进行一个测试：

## SwanLab简介

[SwanLab](https://github.com/swanhubx/swanlab) 是一个开源的模型训练记录工具，面向AI研究者，提供了训练可视化、自动日志记录、超参数记录、实验对比、多人协同等功能。在SwanLab上，研究者能基于直观的可视化图表发现训练问题，对比多个实验找到研究灵感，并通过在线链接的分享与基于组织的多人协同训练，打破团队沟通的壁垒。

**为什么要记录训练**

相较于软件开发，模型训练更像一个实验科学。一个品质优秀的模型背后，往往是成千上万次实验。研究者需要不断尝试、记录、对比，积累经验，才能找到最佳的模型结构、超参数与数据配比。在这之中，如何高效进行记录与对比，对于研究效率的提升至关重要。

SwanLab与Transformers已经做好了集成，用法是在Trainer的 `callbacks`参数中添加 `SwanLabCallback`实例，就可以自动记录超参数和训练指标，简化代码如下：

首次使用SwanLab，需要先在[官网](https://swanlab.cn/)注册一个账号，然后在用户设置页面复制你的API Key，然后在训练开始提示登录时粘贴即可，后续无需再次登录。

更多用法可参考[快速开始](https://docs.swanlab.cn/zh/guide_cloud/general/quick-start.html)、[Transformers集成](https://docs.swanlab.cn/zh/guide_cloud/integration/integration-huggingface-transformers.html)。

## 加载模型和 tokenizer

注意，最好使用 `Glm4MoeLiteForCausalLM`类加载模型

```

tokenizer = AutoTokenizer.from_pretrained(your_model_path,trust_remote_code=True)

model = Glm4MoeLiteForCausalLM.from_pretrained(

pretrained_model_name_or_path=your_model_path,

torch_dtype=torch.bfloat16,

device_map="auto",

trust_remote_code=True,

config = LoraConfig(

task_type=TaskType.CAUSAL_LM,

target_modules=["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],

inference_mode=False, # 训练模式

r=8, # Lora 秩

lora_alpha=32, # Lora alpha

lora_dropout=0.1 # Dropout 比例

)

```

## Training Arguments

- `output_dir`：模型的输出路径

- `per_device_train_batch_size`：每张卡上的 `batch_size`

- `gradient_accumulation_steps`: 梯度累计

- `num_train_epochs`：顾名思义 `epoch`

## 使用 Trainer 训练

```

trainer = Trainer(

model=model,

args=args,

train_dataset=tokenized_id,

data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),

callbacks=[swanlab_callback] # 传入之前的swanlab_callback

)

trainer.train()

```

## 加载 lora 权重推理

得到任意 `checkpoints` 之后加载 `lora` 权重进行推理：

```

甄嬛。臣女家父是太医院院判甄远道。臣女家父与太医院有旧，臣女自幼便在太医院长大

```
