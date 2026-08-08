"""PyTorch 官方 Learn the Basics 教程中的三层全连接网络，用于 MNIST。"""

import torch
from torch import nn


class TutorialMNISTModel(nn.Module):
    """官方教程结构：784 → 512 → 512 → 10，共三个 Linear 层。"""

    def __init__(self) -> None:
        super().__init__()
        self.hidden_size = 512  # 保留此属性，方便模型文件记录网络结构。
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28 * 28, 512),  # [B, 784] → [B, 512]
            nn.ReLU(),               # 负值变为 0，尺寸保持 [B, 512]
            nn.Linear(512, 512),     # [B, 512] → [B, 512]
            nn.ReLU(),               # 再次引入非线性，尺寸保持 [B, 512]
            nn.Linear(512, 10),      # [B, 512] → [B, 10]
        )

    def forward(self, images: torch.Tensor, return_steps: bool = False):
        """执行官方结构；教学页面需要时额外返回每层中间张量。"""
        pixels = self.flatten(images)                         # [B,1,28,28] → [B,784]
        hidden1_before_relu = self.linear_relu_stack[0](pixels)  # [B,784] → [B,512]
        hidden1 = self.linear_relu_stack[1](hidden1_before_relu) # [B,512] → [B,512]
        hidden2_before_relu = self.linear_relu_stack[2](hidden1) # [B,512] → [B,512]
        hidden2 = self.linear_relu_stack[3](hidden2_before_relu) # [B,512] → [B,512]
        logits = self.linear_relu_stack[4](hidden2)              # [B,512] → [B,10]
        if return_steps:
            return logits, {
                "pixels": pixels,
                "hidden1_before_relu": hidden1_before_relu,
                "hidden1_after_relu": hidden1,
                "hidden2_before_relu": hidden2_before_relu,
                "hidden2_after_relu": hidden2,
                "logits": logits,
            }
        return logits
