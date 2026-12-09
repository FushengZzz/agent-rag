# gemma-3-4b-it AMD环境准备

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
