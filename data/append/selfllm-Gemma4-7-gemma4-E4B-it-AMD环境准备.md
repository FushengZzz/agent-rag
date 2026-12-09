# gemma-4-E4B-it AMD环境准备

> 与 **AMD Ryzen AI / Lemonade** 搭配部署时，多模态权重说明见 [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it)；GGUF 见 [ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)。概述：[Gemma 4 博文](https://huggingface.co/blog/gemma4)。

## 环境准备

本文基础环境如下：

```
----------------
Windows11
CPU AI 395
内存 128G
----------------
   conda activate 
   ```
   其中 `` 是安装程序创建的 conda 环境名称（默认为 `ryzen-ai-1.6.1`）

3. **运行测试**
   ```bash
   cd %RYZEN_AI_INSTALLATION_PATH%/quicktest
   python quicktest.py
   ```

4. **验证结果**
   - `quicktest.py` 脚本会设置环境并运行一个简单的 CNN 模型
   - 成功运行时，您将看到类似以下的输出，这表明模型正在 NPU 上运行，并且 Ryzen AI 软件的安装成功：
   ```
   [Vitis AI EP] No. of Operators :   NPU   398 VITIS_EP_CPU     2
   [Vitis AI EP] No. of Subgraphs :   NPU     1 Actually running on NPU     1
   Test Passed
   ```

> **注意**：Ryzen AI 软件安装文件夹的完整路径存储在 `RYZEN_AI_INSTALLATION_PATH` 环境变量中。

---
