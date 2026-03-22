# MNIST 手写数字分类（ResNet-101, PyTorch）

## 1. 项目简介
本项目使用 `torchvision.models.resnet101` 在 MNIST 数据集上进行手写数字分类（10 类）。

## 2. 环境要求
- Python >= 3.8
- PyTorch
- torchvision
- matplotlib
- tensorboard

## 3. 安装依赖
```bash
pip install torch torchvision matplotlib tensorboard
```

## 4. MNIST 数据（本地，不重复下载）

将四个原始文件放在：

`./data/MNIST/mnist_data/`

文件名需为：

- `train-images-idx3-ubyte`
- `train-labels-idx1-ubyte`
- `t10k-images-idx3-ubyte`
- `t10k-labels-idx1-ubyte`

若某项为**同名文件夹**，请在文件夹内只保留一个数据文件（脚本会取排序后的第一个文件）。

## 5. 运行训练

```bash
python mnist_resnet101.py
```

## 6. TensorBoard 查看 Loss / Accuracy 曲线

```bash
tensorboard --logdir=runs
```

浏览器打开提示的地址（一般为 `http://localhost:6006`），在 **Scalars** 中查看 `Loss/train`、`Loss/test` 等。