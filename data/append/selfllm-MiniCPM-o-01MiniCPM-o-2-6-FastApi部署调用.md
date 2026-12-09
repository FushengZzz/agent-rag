# MiniCPM-o 2.6 FastApi部署调用

## 环境配置

基础环境如下：

```
----------------
ubuntu 22.04
Python 3.12.3
cuda 12.1
pytorch 2.3.0
----------------
```

打开终端或新建 `Jupyter.ipynb` 文件，换源加速及安装魔搭依赖

```shell
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.20.0
```

官方环境打包文件传送门：https://github.com/OpenBMB/MiniCPM-o/blob/main/requirements_o2.6.txt

下载到所属路径下，一键`pip`安装

```shell
pip install -r requirements_o2.6.txt
```

或手动`pip`安装

```shell
pip install Pillow==10.1.0 torch==2.3.1 torchaudio==2.3.1 torchvision==0.18.1 transformers==4.44.2 sentencepiece==0.2.0 vector-quantize-pytorch==1.18.5 vocos==0.1.0 accelerate==1.2.1 timm==0.9.10 soundfile==0.12.1 librosa==0.9.0 decord moviepy fastapi uvicorn python-multipart
```

检查是否有漏装或者报错

> 考虑到部分同学配置环境可能会遇到一些问题，我们在 AutoDL 平台准备了 InternLM3-8b-Instruct 的环境镜像，点击下方链接并直接创建 AutoDL 示例即可。
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-minicpm-o***

## 模型下载

下载 `MiniCPM-o 2.6`模型文件

使用 `modelscope` 中的 `snapshot_download` 函数下载模型，第一个参数为模型名称，参数 `cache_dir` 为模型的下载路径。

```python
from modelscope import snapshot_download
# cache_dir记得修改为自己的目录路径
model_dir = snapshot_download('OpenBMB/MiniCPM-o-2_6', cache_dir='/root/autodl-tmp', revision='master')
```

魔搭社区传送门：[MiniCPM-o-2_6 · 模型库](https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-2_6)

## API Server 部署

新建 `api_server.py` 文件并粘贴以下代码，均已详细注释，检查是否有将主程序入口的 `model`、`tokenizer` 中的模型路径替换为自己刚下载的模型文件具体路径：

在终端输入以下命令启动`fastapi`服务

```shell
# cd到自己存放代码的文件的路径，如 cd /root/autodl-tmp
python api_server.py
```

出现如下信息说明启动成功，默认部署在`6006` 端口

## 单张图片输入-单轮对话

新建 `1image_1conv.py` 文件并粘贴以下代码，注意在注释位置修改自己具体输入图片的存放路径：

样例图片如下图：

运行命令进行单张图片单轮对话：

```shell
# cd到自己存放代码的文件的路径，如 cd /root/autodl-tmp
python 1image_1conv.py
```

调用结果如下所示：

## 单张照片输入-多次对话

新建 `1image_mconv.py` 文件并粘贴以下代码，同样注意修改为自己具体输入图片的存放路径：

样例图片同上图的猫猫：

运行命令进行单张图片多轮对话：

```shell
python 1image_mconv.py
```

调用结果如下所示：

## 多张图片输入-对话

新建 `mimage.py` 文件并粘贴以下代码，同样注意修改为自己具体输入图片的存放路径：

样例图片同上的猫猫和新的勾勾：

运行命令进行单张图片多轮对话：

```shell
python mimage.py
```

调用结果如下所示：

## 视频输入-对话

新建 `1video.py` 文件并粘贴以下代码，同样注意修改为自己具体输入图片的存放路径：

样例视频：

[video.mp4](images/01-11.mp4)

运行命令进行单张图片多轮对话：

```shell
python 1video.py
```

调用结果如下所示：
