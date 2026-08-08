"""训练入口：所有可调参数都集中放在 config.py。"""

import os  # 读取调试启动配置传入的环境变量。

import torch  # PyTorch 提供张量计算、GPU 支持、优化器和模型保存功能。

import config  # 从唯一的配置文件读取模型、数据、训练和设备参数。
from mnist_project.data import create_data_loaders  # 导入创建训练集和测试集加载器的函数。
from mnist_project.engine import evaluate, train_one_epoch  # 导入训练一轮和测试模型的函数。
from mnist_project.tutorial_model import TutorialMNISTModel  # 导入 PyTorch 教程的三层网络。


def main():  # 按顺序组织数据加载、模型训练、测试和保存流程。
    if os.environ.get("DEBUG_BREAKPOINT") == "1":  # 仅通过调试配置启动时在这里暂停。
        breakpoint()
    torch.manual_seed(config.RANDOM_SEED)  # 使用配置中的随机种子，使模型初始化尽量可以复现。
    use_cuda = torch.cuda.is_available() and not config.FORCE_CPU  # 根据硬件和配置决定是否启用 CUDA。
    device = torch.device("cuda" if use_cuda else "cpu")  # 创建后续所有计算共用的设备对象。
    print(f"计算设备：{device}")  # 告诉用户实际使用了哪个计算设备。

    train_loader, test_loader = create_data_loaders(  # 根据集中配置准备训练和测试数据。
        config.DATA_DIR,  # 传入数据目录。
        config.BATCH_SIZE,  # 传入每批图片数量。
        config.USE_FAKE_DATA,  # 决定使用真实数据还是流程测试数据。
        config.TRAIN_SAMPLE_COUNT,  # 训练只使用 64 张图片。
        config.TRAIN_IMAGE_INDEX,  # 指定训练图片区间的起始编号。
    )  # 数据加载器创建结束。
    model = TutorialMNISTModel().to(device)  # 创建 784→512→512→10 三层模型并移动到目标设备。
    # SGD 最容易理解：新参数 = 旧参数 - learning_rate × 梯度。
    optimizer = torch.optim.SGD(model.parameters(), lr=config.LEARNING_RATE)  # 按配置创建 SGD 优化器。

    for epoch in range(1, config.EPOCHS + 1):  # 从第 1 轮循环到配置中的最后一轮。
        train_loss = train_one_epoch(model, train_loader, optimizer, device)  # 使用全部训练图片学习一次。
        test_loss, accuracy = evaluate(model, test_loader, device)  # 用未参与训练的图片检查效果。
        print(f"第 {epoch:02d}/{config.EPOCHS:02d} 轮 | 训练损失 {train_loss:.4f} | "
              f"测试损失 {test_loss:.4f} | 准确率 {accuracy:.2%}")  # 输出本轮的三个关键指标。

    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)  # 如果 artifacts 目录不存在就自动创建。
    torch.save({"model_state": model.state_dict(), "hidden_size": model.hidden_size}, config.MODEL_PATH)  # 保存模型。
    print(f"模型已保存：{config.MODEL_PATH}")  # 显示模型文件位置，便于随后运行推理。


if __name__ == "__main__":  # 只有直接执行 train.py 时才开始训练。
    main()  # 调用上面定义的主函数。
