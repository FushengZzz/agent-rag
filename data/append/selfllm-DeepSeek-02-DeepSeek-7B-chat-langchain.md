# DeepSeek-7B-chat langchain 接入

这篇主要讲 `DeepSeek-7B-chat` 如何对接`Langchain`中 `langchain.llms.base` 的 `LLM` 模块，其他关于如何对接向量数据库和`gradio`的部分请参考[internLM langchain](../InternLM/06-InternLM接入LangChain搭建知识库助手.md)模块。

## 安装依赖

除了需要安装模型的运行依赖之外，还需要安装 langchain 依赖。

```bash
pip install langchain==0.0.292
```

## DeepSeek-7B-chat 接入 LangChain

为便捷构建 LLM 应用，我们需要基于本地部署的 DeepSeek-7B-chat，自定义一个 LLM 类，将 DeepSeek-7B-chat 接入到 LangChain 框架中。完成自定义 LLM 类之后，可以以完全一致的方式调用 LangChain 的接口，而无需考虑底层模型调用的不一致。

基于本地部署的 DeepSeek-7B-chat 自定义 LLM 类并不复杂，我们只需从 LangChain.llms.base.LLM 类继承一个子类，并重写构造函数与 `_call` 函数即可：

## 调用

然后就可以像使用任何其他的langchain大模型功能一样使用了。

```python
llm = DeepSeek_LLM('/root/autodl-tmp/deepseek-ai/deepseek-llm-7b-chat')

llm('你好')
```

如下图所示：
