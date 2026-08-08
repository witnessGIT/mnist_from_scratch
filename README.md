# 看得见每一步计算的 MNIST 项目

这是一个面向零基础学习者的手写数字识别项目。它包含完整的**训练、测试、保存模型、加载模型和推理**流程。

主模型采用 PyTorch 官方 Learn the Basics 教程中的三层全连接结构，实现在
`mnist_project/tutorial_model.py`：

```python
nn.Flatten()
nn.Linear(28 * 28, 512)
nn.ReLU()
nn.Linear(512, 512)
nn.ReLU()
nn.Linear(512, 10)
```

数据尺寸依次变化为：`[B,1,28,28] → [B,784] → [B,512] → [B,512] → [B,10]`。
官方结构参考：https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html
`mnist_project/model.py` 仍保留原来的手写 Softmax、交叉熵和两层模型，供公式对照。

## 目录结构

```text
mnist_from_scratch/
├── config.py             # 所有需要修改的参数都集中在这里
├── mnist_project/
│   ├── model.py       # 模型、Softmax、交叉熵的明确计算
│   ├── tutorial_model.py # 当前使用的 PyTorch 官方教程三层模型
│   ├── data.py        # 下载并分批读取 MNIST
│   └── engine.py      # 一轮训练与测试的完整步骤
├── tests/test_model.py
├── train.py           # 训练并保存模型
├── infer.py           # 加载模型并推理
├── step_debug.py      # 浏览器单步调试及每批 8 张图片的逐层可视化
├── visualize.py       # 生成训练过程 HTML 报告
└── requirements.txt
```

## 1. 安装与测试

```bash
cd /workspace/mnist_from_scratch
source /venv/main/bin/activate
uv pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## 2. 配置

打开 `config.py`，所有可调参数都在这一个文件中，并已按用途分组：

- 路径：`DATA_DIR`、`MODEL_PATH`
- 模型：固定使用官方教程的 `784 → 512 → 512 → 10` 三层结构
- 训练：`EPOCHS`、`BATCH_SIZE`、`LEARNING_RATE`、`RANDOM_SEED`、`USE_FAKE_DATA`
- 小数据教学：`TRAIN_SAMPLE_COUNT`、`TRAIN_IMAGE_INDEX`
- 设备：`FORCE_CPU`
- 推理：`IMAGE_PATH`、`INVERT_IMAGE`、`TEST_INDEX`

## 3. 训练

```bash
python train.py
```

MNIST 首次运行时下载到 `data/`，训练后的模型保存到 `artifacts/mnist_model.pt`。训练轮数、批次大小、学习率、CPU/GPU 等都在 `config.py` 修改。只检查流程时，把 `USE_FAKE_DATA` 临时改成 `True`，并把 `EPOCHS` 改成 `1`。

当前训练集从 `TRAIN_IMAGE_INDEX` 开始选取 64 张图片，`BATCH_SIZE = 8`，所以每轮正好
训练 8 批。这样既能观察批量计算，又不会让教学演示等待太久。要恢复完整 MNIST 训练，将
`TRAIN_SAMPLE_COUNT` 改为 `None`。

## 4. 推理

识别 MNIST 测试集第 0 张图片：

```bash
python infer.py
```

默认识别 `config.py` 中 `TEST_INDEX` 指定的测试图片。识别自己的图片时，修改：

```python
IMAGE_PATH = PROJECT_DIR / "my_digit.png"
```

MNIST 是“黑底白字”。若图片是常见的“白底黑字”，将 `INVERT_IMAGE` 改成 `True`。推理会打印每一步张量形状、数字 0~9 的概率和最终答案。

## 5. 可视化整个运行过程

```bash
python visualize.py
```

脚本会在远程端真实执行训练，并生成 `artifacts/training_visualization.html`。打开该文件可逐步
播放“加载一批图片 → 前向传播 → 计算损失 → 反向传播 → SGD 更新参数 → 测试评估”，同时
查看图片、预测概率、中间张量、梯度、参数变化、损失和准确率。

默认用假数据快速生成；观察真实 MNIST 小批量训练时运行：

```bash
python visualize.py --real-data --epochs 10
```

## 6. 下次直接启动网页单步调试器

在项目根目录运行：

```bash
cd /root/mnist_from_scratch
python step_debug.py --port 8765
```

然后打开 http://localhost:8765/。如果使用 Cursor Remote，在 Ports 面板转发端口 `8765`。
页面每次点击“下一步”才执行下一个训练步骤，并显示当前真实源码行。

当前每轮使用 64 张真实 MNIST 图片，每批 8 张，共 8 批。对于当前批次的每一张图片，页面
分别显示以下状态图：

| 阶段 | 单张图片输入尺寸 | 单张图片输出尺寸 | 页面显示内容 |
|---|---:|---:|---|
| 原图 | — | `1×28×28` | 黑白灰度图，像素范围 0～1 |
| Flatten | `1×28×28` | `784` | 将二维像素排成一维，不改变数值 |
| Linear 1 | `784` | `512` | 第一隐藏层 ReLU 前特征图 |
| ReLU 1 | `512` | `512` | 第一隐藏层激活图，负数变 0 |
| Linear 2 | `512` | `512` | 第二隐藏层 ReLU 前特征图 |
| ReLU 2 | `512` | `512` | 第二隐藏层激活图，负数变 0 |
| Linear 3 | `512` | `10` | 数字 0～9 的 logits 原始得分 |
| Softmax | `10` | `10` | 数字 0～9 的概率，总和为 1 |

中间特征不是普通照片，因此页面把数值画成热力图。每张状态图标题都包含图片编号、阶段和
尺寸转换，图下方给出最小值、最大值及该阶段的含义。

页面还会为每个一维中间状态生成一张灰度“特征图片”，做法与 Flatten 相反：按神经元编号
从左到右、从上到下填入最接近正方形的网格。`64 → 8×8`、`512 → 23×23（补 17 格）`、
`784 → 28×28`、`10 → 4×4（补 6 格）`。补齐格使用灰蓝色标记，不属于真实数据。需要注意：
隐藏层格子的相邻关系只是编号相邻，不代表它们在原图上也处于相邻位置。

## 一次训练究竟发生了什么？

每批图片依次执行：前向传播得到 10 个得分；Softmax 得到概率；交叉熵衡量错误；`backward()` 用链式法则得到每个参数的梯度；SGD 按 `新参数 = 旧参数 - 学习率 × 梯度` 更新参数。只有通用的自动求导仍由 PyTorch 完成，模型与损失的数学公式都已在本项目代码中展开。
