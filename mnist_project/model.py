"""一个不把关键计算藏进 nn.Linear/nn.Sequential 的 MNIST 模型。"""

import math  # math.sqrt 用于计算适合参数初始化的数值范围。

import torch  # PyTorch 提供张量创建、矩阵运算和数学函数。
from torch import nn  # nn.Module 和 nn.Parameter 让 PyTorch 能管理模型参数。


class MNISTModel(nn.Module):  # 继承 nn.Module，使模型支持调用、保存和移动到 GPU。
    """784 -> 128 -> 10 的全连接网络。

    一张图片是 28×28=784 个数。每个神经元都做同一件事：
        输出 = 输入 @ 权重的转置 + 偏置
    """

    def __init__(self, hidden_size: int = 128) -> None:  # hidden_size 表示隐藏层神经元数量。
        super().__init__()  # 初始化父类，使下面的四组 Parameter 能被自动登记。
        self.hidden_size = hidden_size  # 保存结构配置，加载模型时需要使用相同数值。

        # W1 有 hidden_size 行：每一行属于一个隐藏层神经元。
        self.W1 = nn.Parameter(torch.empty(hidden_size, 28 * 28))  # 创建形状 [128,784] 的第一层权重。
        self.b1 = nn.Parameter(torch.zeros(hidden_size))  # 创建形状 [128] 的第一层偏置，初始值为 0。
        # W2 有 10 行：分别负责数字 0、1、...、9 的得分。
        self.W2 = nn.Parameter(torch.empty(10, hidden_size))  # 创建形状 [10,128] 的输出层权重。
        self.b2 = nn.Parameter(torch.zeros(10))  # 创建形状 [10] 的输出层偏置，每个数字一个。

        # 随机初始化打破神经元之间的对称性。除法让初始数值不过大。
        nn.init.uniform_(self.W1, -1 / math.sqrt(28 * 28), 1 / math.sqrt(28 * 28))  # 均匀随机初始化 W1。
        nn.init.uniform_(self.W2, -1 / math.sqrt(hidden_size), 1 / math.sqrt(hidden_size))  # 均匀随机初始化 W2。

    def forward(self, images: torch.Tensor, return_steps: bool = False):  # 定义图片如何一步步变成分类得分。
        """明确写出前向传播的每一步，不调用 nn.Linear 或 nn.ReLU。"""
        batch_size = images.shape[0]  # 读取 B；例如一次输入 64 张图时 B=64。

        # 第 1 步：[B, 1, 28, 28] -> [B, 784]。B 表示一批图片的数量。
        pixels = images.reshape(batch_size, 28 * 28)  # 只改变排列形状，不改变任何像素值。

        # 第 2 步：隐藏层线性计算。广播机制会给一批中的每张图加同一个 b1。
        hidden_before_relu = pixels @ self.W1.T + self.b1  # [B,784]@[784,128]+[128] -> [B,128]。

        # 第 3 步：ReLU(x)=max(0,x)，负数变 0，正数不变。
        hidden = torch.maximum(hidden_before_relu, torch.zeros_like(hidden_before_relu))  # 逐元素执行 max(x,0)。

        # 第 4 步：得到 10 个类别的原始得分 logits。最大者就是预测类别。
        logits = hidden @ self.W2.T + self.b2  # [B,128]@[128,10]+[10] -> [B,10]。

        if return_steps:  # 推理演示需要查看中间结果时进入此分支。
            return logits, {  # 除最终得分外，再返回一个保存各步骤张量的字典。
                "pixels": pixels,  # 展平后的原始像素。
                "hidden_before_relu": hidden_before_relu,  # 激活前的隐藏层结果。
                "hidden_after_relu": hidden,  # ReLU 激活后的隐藏层结果。
                "logits": logits,  # 十个数字的最终原始得分。
            }  # 中间结果字典到这里结束。
        return logits  # 普通训练只需要最终得分，不返回中间结果以保持接口简单。


def softmax(logits: torch.Tensor) -> torch.Tensor:  # 输入 [B,10]，输出同形状的概率。
    """把任意得分转成总和为 1 的概率；减最大值可避免 exp 溢出。"""
    shifted = logits - logits.max(dim=1, keepdim=True).values  # 每行减去自身最大值，概率不变但数值更安全。
    exponentials = torch.exp(shifted)  # 对每个平移后的得分计算 e 的幂，使结果全部为正数。
    return exponentials / exponentials.sum(dim=1, keepdim=True)  # 每个正数除以该行总和，得到总和为 1 的概率。


def cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:  # 将一批预测压缩为一个平均损失。
    """手写多分类交叉熵：每张图的损失为 -log(正确数字的概率)。"""
    probabilities = softmax(logits)  # 首先把十个原始得分转换成十个概率。
    row_numbers = torch.arange(labels.shape[0], device=labels.device)  # 创建 [0,1,...,B-1] 用来定位每张图片。
    correct_probabilities = probabilities[row_numbers, labels]  # 从每行取出正确数字对应的概率。
    return (-torch.log(correct_probabilities + 1e-12)).mean()  # 正确概率越接近 1，平均负对数损失越接近 0。
