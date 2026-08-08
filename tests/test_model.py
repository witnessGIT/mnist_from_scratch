import unittest  # unittest 是 Python 自带的自动化测试框架。

import torch  # torch 用来创建测试张量、模型优化器和 CPU 设备。
from torch.utils.data import DataLoader, TensorDataset  # 用内存张量构造无需下载的小型测试数据集。

from mnist_project.data import create_data_loaders  # 验证单图片训练模式的数据集大小。
from mnist_project.engine import evaluate, train_one_epoch  # 导入要验证的训练和评估函数。
from mnist_project.model import MNISTModel, cross_entropy, softmax  # 导入要验证的模型和数学函数。
from mnist_project.tutorial_model import TutorialMNISTModel  # 验证官方教程三层结构及各层尺寸。


class TestMNISTProject(unittest.TestCase):  # 将相关测试组织在同一个测试类中。
    def setUp(self):  # 每项测试开始前重新创建相同的模型和数据。
        torch.manual_seed(42)  # 固定随机种子，使测试结果可重复。
        self.model = MNISTModel(hidden_size=16)  # 使用较小隐藏层，让测试更快完成。
        self.loader = DataLoader(TensorDataset(torch.rand(20, 1, 28, 28), torch.arange(20) % 10), 5)  # 创建 20 个样本。
        self.device = torch.device("cpu")  # 测试固定使用 CPU，避免依赖机器是否有 GPU。

    def test_forward_steps_and_shape(self):  # 验证前向传播每一步的张量形状。
        logits, steps = self.model(torch.rand(4, 1, 28, 28), return_steps=True)  # 输入 4 张随机图片。
        self.assertEqual(logits.shape, (4, 10))  # 每张图片必须产生 10 个数字得分。
        self.assertEqual(steps["pixels"].shape, (4, 784))  # 每张 28×28 图片必须展平为 784 个数。
        self.assertEqual(steps["hidden_after_relu"].shape, (4, 16))  # 测试模型的隐藏层有 16 个神经元。

    def test_probabilities_and_loss(self):  # 验证 Softmax 和交叉熵满足基本数学性质。
        logits = torch.tensor([[1.0, 2.0, 3.0]])  # 构造一个包含三个类别得分的简单例子。
        self.assertAlmostEqual(softmax(logits).sum().item(), 1.0, places=6)  # 三个概率之和应等于 1。
        self.assertGreater(cross_entropy(logits, torch.tensor([2])).item(), 0)  # 有限预测的损失应大于 0。

    def test_training_updates_parameters(self):  # 验证完整训练和测试流程确实有效。
        before = self.model.W1.detach().clone()  # 复制训练前的 W1，供训练后比较。
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)  # 创建与正式训练一致的 SGD 优化器。
        loss = train_one_epoch(self.model, self.loader, optimizer, self.device)  # 在小型数据上训练一轮。
        self.assertGreater(loss, 0)  # 确认训练函数返回有效的正损失。
        self.assertFalse(torch.equal(before, self.model.W1))  # 确认训练确实改变了模型参数。
        test_loss, accuracy = evaluate(self.model, self.loader, self.device)  # 执行一次完整评估。
        self.assertGreater(test_loss, 0)  # 确认评估损失有效。
        self.assertTrue(0 <= accuracy <= 1)  # 准确率必须位于 0 到 1 之间。

    def test_limited_training_loader(self):  # 验证教学模式按每批 8 张读取共 64 张图片。
        train_loader, test_loader = create_data_loaders(
            "data", batch_size=8, use_fake_data=True,
            train_sample_count=64, train_image_index=7,
        )
        images, labels = next(iter(train_loader))
        self.assertEqual(len(train_loader.dataset), 64)
        self.assertEqual(len(train_loader), 8)
        self.assertEqual(images.shape, (8, 1, 28, 28))
        self.assertEqual(labels.shape, (8,))
        self.assertEqual(len(test_loader.dataset), 128)  # 测试集保持完整，仍可衡量泛化能力。

    def test_tutorial_three_layer_model(self):  # 验证 784→512→512→10 官方教程结构。
        model = TutorialMNISTModel()
        logits, steps = model(torch.rand(8, 1, 28, 28), return_steps=True)
        self.assertEqual(steps["pixels"].shape, (8, 784))
        self.assertEqual(steps["hidden1_after_relu"].shape, (8, 512))
        self.assertEqual(steps["hidden2_after_relu"].shape, (8, 512))
        self.assertEqual(logits.shape, (8, 10))


if __name__ == "__main__":  # 允许用户直接运行此文件执行测试。
    unittest.main()  # 自动发现并运行 TestMNISTProject 中所有 test_ 开头的方法。
