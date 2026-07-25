"""这个包包含最基础的 MNIST 模型、数据加载、训练和评估功能。"""

from .model import MNISTModel  # 从模型模块导出 MNISTModel，方便外部直接从包中导入模型类。

__all__ = ["MNISTModel"]  # 明确声明本包对外公开的对象，避免无关名称被通配符导入。
