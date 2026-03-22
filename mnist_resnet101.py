"""
MNIST classification with ResNet-101 (PyTorch)

[依赖安装]
pip install torch torchvision matplotlib tensorboard

[运行方式]
python mnist_resnet101.py

TensorBoard 查看训练曲线：
tensorboard --logdir=runs

说明：
1) ResNet-101 默认输入是 3 通道，本代码通过“修改第一层卷积”为 1 通道来适配 MNIST。
2) MNIST 从本地 ./data/MNIST/mnist_data 读取（不重复下载）；需放置四个 idx 文件（或同名文件夹内单文件）。
3) 训练结束后会保存：
   - best_resnet101_mnist.pth
   - training_curves.png
   - TensorBoard 日志：runs/ 目录
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms, models
from torchvision.datasets import mnist as mnist_io


# =========================
# 1. 可复现实验
# =========================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 保证复现（会略微影响速度）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================
# 2. 数据加载与预处理
# =========================
class MNISTLocal(datasets.MNIST):
    """
    从本地目录读取 MNIST，不触发网络下载。

    默认原始文件位于：{root}/MNIST/mnist_data/
    需包含（与 torchvision 解压后同名）：
      train-images-idx3-ubyte, train-labels-idx1-ubyte,
      t10k-images-idx3-ubyte, t10k-labels-idx1-ubyte

    若某项为「同名文件夹」，则在该文件夹内自动查找第一个文件作为数据文件。
    """

    @property
    def raw_folder(self) -> str:
        return os.path.join(self.root, "MNIST", "mnist_data")

    def _resolve_raw_path(self, filename: str) -> str:
        path = os.path.join(self.raw_folder, filename)
        if os.path.isfile(path):
            return path
        if os.path.isdir(path):
            for name in sorted(os.listdir(path)):
                fp = os.path.join(path, name)
                if os.path.isfile(fp):
                    return fp
        raise FileNotFoundError(
            f"未找到 MNIST 原始文件：{path}（需要文件或该目录下有一个数据文件）"
        )

    def _check_exists(self) -> bool:
        required = (
            "train-images-idx3-ubyte",
            "train-labels-idx1-ubyte",
            "t10k-images-idx3-ubyte",
            "t10k-labels-idx1-ubyte",
        )
        for fname in required:
            try:
                self._resolve_raw_path(fname)
            except FileNotFoundError:
                return False
        return True

    def _load_data(self):
        prefix = "train" if self.train else "t10k"
        image_file = f"{prefix}-images-idx3-ubyte"
        label_file = f"{prefix}-labels-idx1-ubyte"
        image_path = self._resolve_raw_path(image_file)
        label_path = self._resolve_raw_path(label_file)
        data = mnist_io.read_image_file(image_path)
        targets = mnist_io.read_label_file(label_path)
        return data, targets


def get_dataloaders(
    batch_size: int = 64,
    data_dir: str = "./data",
):
    """
    MNIST 原始大小 28x28。
    ResNet-101 通常用于更大输入，所以这里 resize 到 224x224。

    数据从 {data_dir}/MNIST/mnist_data 读取，download=False，不会重复下载。
    """
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_dataset = MNISTLocal(
        root=data_dir,
        train=True,
        transform=train_transform,
        download=False,
    )
    test_dataset = MNISTLocal(
        root=data_dir,
        train=False,
        transform=test_transform,
        download=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    return train_loader, test_loader


# =========================
# 3. 模型定义（ResNet-101）
# =========================
def build_model(num_classes: int = 10, pretrained: bool = False):
    """
    使用 torchvision.models.resnet101，并适配 MNIST 的单通道输入。

    适配方式：
    - 将第一层卷积从 Conv2d(3, 64, ...) 改为 Conv2d(1, 64, ...)
    """
    # torchvision 新版推荐 weights 参数
    if pretrained:
        weights = models.ResNet101_Weights.DEFAULT
    else:
        weights = None

    model = models.resnet101(weights=weights)

    # 修改输入通道：3 -> 1
    old_conv = model.conv1
    model.conv1 = nn.Conv2d(
        in_channels=1,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=old_conv.bias is not None
    )

    # 如果使用预训练权重，可将原3通道权重平均到1通道（可选）
    if pretrained and old_conv.weight.shape[1] == 3:
        with torch.no_grad():
            model.conv1.weight[:] = old_conv.weight.mean(dim=1, keepdim=True)

    # 修改最后全连接层输出类别数
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


# =========================
# 4. 训练与评估
# =========================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    # 使用 enumerate 获取 batch 索引
    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        # ---- 修改点：打印每个 Batch 的 Loss ----
        # 每 10 个 batch 打印一次，或者在最后一个 batch 打印
        if (batch_idx + 1) % 2 == 0 or (batch_idx + 1) == len(loader):
            print(f"    Step [{batch_idx + 1}/{len(loader)}] | Batch Loss: {loss.item():.4f}")

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    loss = running_loss / total
    acc = correct / total
    return loss, acc


# =========================
# 5. 可视化
# =========================
def plot_curves(train_losses, test_losses, train_accs, test_accs, save_path="training_curves.png"):
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(12, 5))

    # Loss 曲线
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    plt.plot(epochs, test_losses, marker="s", label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    # Accuracy 曲线
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, marker="o", label="Train Accuracy")
    plt.plot(epochs, test_accs, marker="s", label="Test Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()


# =========================
# 6. 主函数
# =========================
def main():
    # ---- 超参数 ----
    seed = 42
    epochs = 10
    batch_size = 64
    lr = 1e-3
    weight_decay = 1e-4
    pretrained = False  # 若为 True，下载 ImageNet 预训练权重

    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders(batch_size=batch_size)

    model = build_model(num_classes=10, pretrained=pretrained).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

    train_losses, test_losses = [], []
    train_accs, test_accs = [], []

    best_test_acc = 0.0
    save_path = "best_resnet101_mnist.pth"

    log_dir = os.path.join("runs", "mnist_resnet101")
    writer = SummaryWriter(log_dir=log_dir)
    print(f"TensorBoard log dir: {os.path.abspath(log_dir)}")

    try:
        for epoch in range(1, epochs + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            test_loss, test_acc = evaluate(model, test_loader, criterion, device)
            scheduler.step()

            train_losses.append(train_loss)
            test_losses.append(test_loss)
            train_accs.append(train_acc)
            test_accs.append(test_acc)

            # TensorBoard：Loss / Accuracy 曲线（横轴为 epoch）
            global_step = epoch
            writer.add_scalar("Loss/train", train_loss, global_step)
            writer.add_scalar("Loss/test", test_loss, global_step)
            writer.add_scalar("Accuracy/train", train_acc, global_step)
            writer.add_scalar("Accuracy/test", test_acc, global_step)
            writer.add_scalar("LR", scheduler.get_last_lr()[0], global_step)

            print(
                f"Epoch [{epoch}/{epochs}] | "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}"
            )

            # 保存最优模型
            if test_acc > best_test_acc:
                best_test_acc = test_acc
                torch.save(model.state_dict(), save_path)
    finally:
        writer.close()

    print(f"\nBest Test Accuracy: {best_test_acc:.4f}")
    print(f"Best model saved to: {os.path.abspath(save_path)}")

    plot_curves(train_losses, test_losses, train_accs, test_accs, save_path="training_curves.png")
    print(f"Training curves saved to: {os.path.abspath('training_curves.png')}")


if __name__ == "__main__":
    main()