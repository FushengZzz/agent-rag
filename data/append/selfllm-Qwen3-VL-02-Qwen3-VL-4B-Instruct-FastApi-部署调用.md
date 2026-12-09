# Qwen3-VL-4B-Instruct FastApi 部署调用

## 环境准备

基础环境：

```
----------------
ubuntu 22.04
python 3.12
cuda 12.8
pytorch 2.8.0
----------------
```
> 本文默认学习者已安装好以上 PyTorch (cuda) 环境，如未安装请自行安装。

### 显卡配置说明

本教程基于**RTX 4090**显卡进行部署，该显卡具有24GB显存，完全满足Qwen3-VL-4B-Instruct模型的运行需求。

### 环境安装
首先 `pip` 换源加速下载并安装依赖包

```shell
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.20.0
pip install fastapi==0.115.4
pip install uvicorn==0.32.0
pip install transformers>=4.51.0
pip install accelerate==1.1.1
pip install torchvision==0.19.0
pip install av==13.1.0
pip install qwen-vl-utils
```

## 模型下载

使用 `modelscope` 中的 `snapshot_download` 函数下载模型，第一个参数为模型名称，参数 `cache_dir` 为模型的下载路径。

新建 `model_download.py` 文件输入以下代码，并运行 `python model_download.py` 执行下载。

```python
# model_download.py
from modelscope import snapshot_download
model_dir = snapshot_download('Qwen/Qwen3-VL-4B-Instruct', cache_dir='/root/autodl-fs', revision='master')
```

> 注意：请记得修改 `cache_dir` 为你自己的模型下载路径。建议使用 `/root/autodl-fs` 目录，这是持久化存储目录，重启机器后数据不会丢失。Qwen3-VL-4B-Instruct模型实际大小约为**9.2GB**（包含所有配置文件和权重文件），下载时间根据网络速度而定。

## 代码准备

### API服务端代码

创建API服务端文件 `api_server_qwen3vl_simple.py`，该文件包含了完整的FastAPI服务实现，支持文本和图像的多模态问答功能。

> **重要提示**：根据实际情况修改 `model_name_or_path` 变量中的模型路径。

## 启动API服务

在终端中运行以下命令启动API服务：

```shell
python api_server_qwen3vl_simple.py
```

启动成功后，你将看到类似以下的输出：

```
INFO:     Started server process [12345]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

### 测试API服务

### 测试客户端代码

创建测试脚本 `test_simple_api.py`，用于验证图像问答API服务的功能。

> **重要提示**：该测试脚本使用在线图片链接进行测试，无需本地图片文件，更加便于使用。测试图片来源：`https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg`

执行后得到的返回结果如下所示：

## 常见问题

### Q1: 模型加载失败
**问题**: 出现 "CUDA out of memory" 错误
**解决方案**: 
- 确保RTX 4090有足够的显存空间
- 尝试使用量化配置减少显存占用
- 检查是否有其他程序占用显存

### Q2: 推理速度慢
**问题**: 模型推理响应时间过长
**解决方案**:
- 减少 `max_tokens` 参数值
- 使用量化模型
- 确保CUDA和PyTorch版本兼容

# 进阶：视频问答功能

## 视频问答API服务

除了基础的图像问答功能，Qwen3-VL-4B-Instruct还支持视频内容理解。我们可以创建一个增强版的API服务来支持视频输入。

### 创建视频问答服务

新建 `api_server_qwen3vl_video.py` 文件：

### 启动视频问答服务

```bash
python api_server_qwen3vl_video.py
```

## 视频问答测试

### 创建测试脚本

新建 `test_video_api.py` 文件：

### 运行测试

```bash
python test_video_api.py
```
