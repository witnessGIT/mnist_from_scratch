# 看得见每一步计算的 MNIST 项目

这是一个面向零基础学习者的手写数字识别项目。它包含完整的**训练、测试、保存模型、加载模型和推理**流程。

模型没有用 `nn.Sequential`、`nn.Linear`、`nn.ReLU` 和 `nn.CrossEntropyLoss` 隐藏关键计算。打开 `mnist_project/model.py` 就能直接看到：

```python
pixels = images.reshape(batch_size, 784)
hidden_before_relu = pixels @ W1.T + b1
hidden = maximum(hidden_before_relu, 0)
logits = hidden @ W2.T + b2
probabilities = exp(logits) / sum(exp(logits))
loss = mean(-log(正确类别的概率))
```

## 目录结构

```text
mnist_from_scratch/
├── config.py             # 所有需要修改的参数都集中在这里
├── mnist_project/
│   ├── model.py       # 模型、Softmax、交叉熵的明确计算
│   ├── data.py        # 下载并分批读取 MNIST
│   └── engine.py      # 一轮训练与测试的完整步骤
├── tests/test_model.py
├── train.py           # 训练并保存模型
├── infer.py           # 加载模型并推理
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
- 模型：`HIDDEN_SIZE`
- 训练：`EPOCHS`、`BATCH_SIZE`、`LEARNING_RATE`、`RANDOM_SEED`、`USE_FAKE_DATA`
- 设备：`FORCE_CPU`
- 推理：`IMAGE_PATH`、`INVERT_IMAGE`、`TEST_INDEX`

## 3. 训练

```bash
python train.py
```

MNIST 首次运行时下载到 `data/`，训练后的模型保存到 `artifacts/mnist_model.pt`。训练轮数、批次大小、学习率、CPU/GPU 等都在 `config.py` 修改。只检查流程时，把 `USE_FAKE_DATA` 临时改成 `True`，并把 `EPOCHS` 改成 `1`。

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

## 一次训练究竟发生了什么？

每批图片依次执行：前向传播得到 10 个得分；Softmax 得到概率；交叉熵衡量错误；`backward()` 用链式法则得到每个参数的梯度；SGD 按 `新参数 = 旧参数 - 学习率 × 梯度` 更新参数。只有通用的自动求导仍由 PyTorch 完成，模型与损失的数学公式都已在本项目代码中展开。
