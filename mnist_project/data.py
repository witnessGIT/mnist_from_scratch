"""MNIST 数据读取。ToTensor 会把 0~255 的像素转换成 0~1。"""

from pathlib import Path  # Path 让目录参数既能接收字符串，也能接收路径对象。

from torch.utils.data import DataLoader, Subset  # DataLoader 分批读取，Subset 可选取单张图片。
from torchvision import datasets, transforms  # datasets 提供 MNIST，transforms 负责图片转换。


def create_data_loaders(data_dir: str | Path = "data", batch_size: int = 64,  # 接收数据目录和批次大小。
                        use_fake_data: bool = False, train_sample_count: int | None = None,
                        train_image_index: int = 0) -> tuple[DataLoader, DataLoader]:  # 返回两个加载器。
    to_tensor = transforms.ToTensor()  # 将 PIL 图片变成形状 [1,28,28]、范围 0~1 的浮点张量。
    if use_fake_data:  # 假数据只用于快速检查代码能否跑通，不能训练出识字能力。
        train_set = datasets.FakeData(512, (1, 28, 28), 10, transform=to_tensor)  # 创建 512 张随机训练图。
        test_set = datasets.FakeData(128, (1, 28, 28), 10, transform=to_tensor, random_offset=512)  # 创建独立测试图。
    else:  # 正常训练时读取真实 MNIST 数据。
        train_set = datasets.MNIST(Path(data_dir), train=True, download=True, transform=to_tensor)  # 读取 60000 张训练图。
        test_set = datasets.MNIST(Path(data_dir), train=False, download=True, transform=to_tensor)  # 读取 10000 张测试图。

    if train_sample_count is not None:  # 教学模式只取一小段数据，便于逐批观察计算过程。
        if train_sample_count < 1:  # 样本数必须是正整数。
            raise ValueError("TRAIN_SAMPLE_COUNT 必须大于 0")
        end_index = train_image_index + train_sample_count  # 计算连续样本区间的右边界。
        if train_image_index < 0 or end_index > len(train_set):  # 防止样本范围超出原始数据集。
            raise ValueError(f"训练图片范围必须位于 0 到 {len(train_set)} 之间")
        train_set = Subset(train_set, range(train_image_index, end_index))  # 只保留指定的连续样本。

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False)  # 固定顺序便于逐步调试复现。
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)  # 测试保持固定顺序，方便复现。
    return train_loader, test_loader  # 同时交回训练和测试加载器。
