"""推理入口：所有可调参数都集中放在 config.py。"""

import torch  # torch 用来加载模型、选择设备并执行模型计算。
from PIL import Image, ImageOps  # PIL 读取灰度图，ImageOps 可以把黑白颜色反转。
from torchvision import datasets, transforms  # 用来读取 MNIST 测试集并将图片转为张量。

import config  # 从唯一的配置文件读取模型路径、图片选项和设备参数。
from mnist_project.model import softmax  # 导入手写 Softmax。
from mnist_project.tutorial_model import TutorialMNISTModel  # 导入训练时相同的教程三层结构。


def load_input():  # 把配置指定的图片处理成模型需要的 [1,1,28,28]。
    if config.IMAGE_PATH is not None:  # 配置了自定义图片时读取该图片。
        image = Image.open(config.IMAGE_PATH).convert("L")  # 打开文件并转成单通道灰度图。
        if config.INVERT_IMAGE:  # 白底黑字与 MNIST 的黑底白字相反，因此可能需要反色。
            image = ImageOps.invert(image)  # 将每个像素变成 255-原像素。
        image = image.resize((28, 28))  # 模型固定接收 28×28，所以统一缩放尺寸。
        return transforms.ToTensor()(image).unsqueeze(0), None  # 转为 [1,1,28,28]；自定义图没有标准答案。
    test_set = datasets.MNIST(config.DATA_DIR, train=False, download=True, transform=transforms.ToTensor())  # 加载测试集。
    image, answer = test_set[config.TEST_INDEX]  # 根据配置编号取出一张 [1,28,28] 图片和它的答案。
    return image.unsqueeze(0), answer  # 在最前面添加批次维度，得到 [1,1,28,28]。


def main():  # 组织加载模型、加载图片、计算概率和打印结果的完整流程。
    use_cuda = torch.cuda.is_available() and not config.FORCE_CPU  # 根据硬件和配置决定是否启用 CUDA。
    device = torch.device("cuda" if use_cuda else "cpu")  # 创建推理计算使用的设备对象。
    checkpoint = torch.load(config.MODEL_PATH, map_location=device, weights_only=True)  # 从配置路径读取参数字典。
    model = TutorialMNISTModel().to(device)  # 创建与训练时一致的 784→512→512→10 模型。
    model.load_state_dict(checkpoint["model_state"])  # 再把训练得到的 W1、b1、W2、b2 填入模型。
    model.eval()  # 切换到评估模式，表示这里只做预测、不做训练。

    image, answer = load_input()  # 得到一张模型可接收的图片和可能存在的正确答案。
    with torch.no_grad():  # 推理无需计算梯度，可节省内存和时间。
        logits, steps = model(image.to(device), return_steps=True)  # 前向传播并保留各层中间结果。
        probabilities = softmax(logits)[0]  # 将 [1,10] 得分转成概率，再取出唯一一行得到 [10]。
        prediction = probabilities.argmax().item()  # 概率最大位置的下标就是预测数字，并转成普通整数。

    print("\n前向传播每一步的张量形状：")  # 先打印标题并用换行分隔内容。
    for name, value in steps.items():  # 依次访问模型返回的每个中间张量。
        print(f"  {name:20s} {list(value.shape)}")  # 打印步骤名称和对应形状。
    print("\n数字 0~9 的概率：")  # 打印十分类概率区域的标题。
    print("  " + "  ".join(f"{i}: {probabilities[i].item():.2%}" for i in range(10)))  # 格式化十个百分比。
    print(f"\n预测结果：{prediction}" + (f"，正确答案：{answer}" if answer is not None else ""))  # 打印最终答案。


if __name__ == "__main__":  # 只有直接执行 infer.py 时才进行推理。
    main()  # 调用推理主函数。
