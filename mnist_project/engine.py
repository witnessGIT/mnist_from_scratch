"""训练与评估：将一次参数学习的所有步骤按顺序摊开。"""

import torch  # 使用 torch 的张量、设备和关闭梯度功能。
from torch.utils.data import DataLoader  # 导入批量数据加载器类型。

from .model import cross_entropy  # 继续使用本项目展开编写的交叉熵。
from .tutorial_model import TutorialMNISTModel  # 使用 PyTorch 官方教程三层模型。


def train_one_epoch(model: TutorialMNISTModel, loader: DataLoader, optimizer, device: torch.device) -> float:  # 完整学习训练集一次。
    model.train()  # 切换为训练模式；这是使用 PyTorch 模型时的标准动作。
    total_loss = 0.0  # 累计所有样本的损失，最后用于计算平均值。
    total_samples = 0  # 记录这一轮一共处理了多少张图片。

    for images, labels in loader:  # 每次取出一批图片 [B,1,28,28] 和答案 [B]。
        images, labels = images.to(device), labels.to(device)  # 数据必须与模型位于同一个设备。

        # 训练一批数据的 4 步：前向计算 -> 算误差 -> 反向求梯度 -> 更新参数。
        logits = model(images)                    # 1. 根据当前参数做预测
        loss = cross_entropy(logits, labels)      # 2. 预测与答案相差多少
        optimizer.zero_grad()                     # 清除上一批留下的梯度
        loss.backward()                           # 3. 链式法则求 d(loss)/d(每个参数)
        optimizer.step()                          # 4. 参数 -= 学习率 × 梯度（由优化器执行）

        batch_size = labels.shape[0]  # B 就是当前批次实际包含的图片数量。
        total_loss += loss.item() * batch_size  # 将批次平均损失还原为这批图片的总损失并累加。
        total_samples += batch_size  # 累加已经训练过的图片数量。

    return total_loss / total_samples  # 返回整套训练集上每张图片的平均损失。


@torch.no_grad()  # 测试不更新参数，因此关闭梯度以节省内存并加快计算。
def evaluate(model: TutorialMNISTModel, loader: DataLoader, device: torch.device) -> tuple[float, float]:  # 测量损失和准确率。
    model.eval()  # 切换为评估模式，明确告诉模型现在只做推理。
    total_loss, total_correct, total_samples = 0.0, 0, 0  # 初始化损失、正确数和总数。
    for images, labels in loader:  # 逐批读取测试图片及其正确答案。
        images, labels = images.to(device), labels.to(device)  # 将本批数据移动到模型所在设备。
        logits = model(images)  # 前向传播，得到每张图片对应的 10 个原始得分。
        loss = cross_entropy(logits, labels)  # 计算本批预测与正确答案之间的损失。
        predictions = logits.argmax(dim=1)  # 沿类别维度寻找最大得分，其下标就是预测数字。
        batch_size = labels.shape[0]  # 读取当前批次的图片数量。
        total_loss += loss.item() * batch_size  # 累加当前批次的总损失。
        total_correct += (predictions == labels).sum().item()  # 比较预测和答案，累加正确数量。
        total_samples += batch_size  # 累加已经测试的图片数量。
    return total_loss / total_samples, total_correct / total_samples  # 返回平均损失和正确率。
