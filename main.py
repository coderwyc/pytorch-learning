"""PyTorch 端到端入门演示（命令行脚本版）。

本脚本用一个微型但完整的 PyTorch 工作流，把仓库 ``notebooks/`` 里的知识点串成
一条可以直接运行的链路：

1. **选设备** —— 通过 ``pytorch_learning.get_device()`` 解析计算设备
   （Apple Silicon 自动使用 MPS，Windows/Linux 优先 CUDA，其余回退 CPU）；
2. **固定随机种子** —— 通过 ``pytorch_learning.set_seed(seed)`` 让实验可复现；
3. **造数据** —— 用 ``torch.randn`` 现场生成两个高斯簇（二分类），不下载任何数据集；
4. **搭模型** —— 一个 ``nn.Sequential`` 小型 MLP：``2 -> hidden -> hidden -> 2``，
   中间使用 ``nn.ReLU``；
5. **训练** —— ``nn.CrossEntropyLoss`` + ``torch.optim.Adam``，按批迭代若干轮；
6. **看结果** —— 打印每轮的训练进度与最终总结（设备、参数量、损失、准确率、耗时）；
7. **画曲线** —— 可选地用 matplotlib 把损失曲线保存到 ``outputs/loss_curve.png``。

辅助包 ``pytorch_learning`` 若未安装，脚本会自动降级为内置的等价实现并给出提示，
因此本脚本永远不会因为缺少辅助包而崩溃。

运行方式（在仓库根目录下）::

    python main.py

常用参数::

    python main.py --epochs 200 --seed 42 --lr 0.01 --hidden 64
    python main.py --device cpu --no-plot
    python main.py --epochs 20 --no-plot --quiet
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn

# --------------------------------------------------------------------------- #
# 辅助包导入（缺失时降级为本地实现，保证脚本始终可运行）
# --------------------------------------------------------------------------- #
try:
    from pytorch_learning import count_parameters, get_device, set_seed

    _PACKAGE_AVAILABLE = True
except ImportError:  # pragma: no cover - 仅在辅助包未安装时触发
    _PACKAGE_AVAILABLE = False

    def get_device(prefer: str | None = None) -> torch.device:
        """本地兜底实现：按 cuda -> mps -> xpu -> cpu 的顺序选设备。"""
        if prefer:
            return torch.device(prefer)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
            return torch.device("xpu")
        return torch.device("cpu")

    def set_seed(seed: int = 42) -> None:
        """本地兜底实现：固定 random / numpy / torch 的随机源。"""
        random.seed(seed)
        try:
            import numpy as np

            np.random.seed(seed)
        except ImportError:  # pragma: no cover - numpy 随 torch 一同安装
            pass
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def count_parameters(module: nn.Module) -> int:
        """本地兜底实现：统计可训练参数量。"""
        return sum(p.numel() for p in module.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# 训练参数常量
# --------------------------------------------------------------------------- #
NUM_SAMPLES = 512
NUM_FEATURES = 2
NUM_CLASSES = 2
BATCH_SIZE = 64
CLASS_MEANS = ((-1.2, -1.2), (1.2, 1.2))
CLASS_STD = 0.9
PROGRESS_EVERY = 20
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
LOSS_CURVE_PATH = OUTPUT_DIR / "loss_curve.png"


def build_dataset(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """生成两个高斯簇构成的非线性可分二分类数据集。

    Args:
        device: 数据最终要放置到的设备。

    Returns:
        ``(features, labels)``，``features`` 形状为 ``[NUM_SAMPLES, NUM_FEATURES]``，
        ``labels`` 形状为 ``[NUM_SAMPLES]``，取值 0 或 1。
    """
    half = NUM_SAMPLES // 2
    samples_per_class = [half, NUM_SAMPLES - half]

    features = []
    labels = []
    for class_index, mean in enumerate(CLASS_MEANS):
        center = torch.tensor(mean, dtype=torch.float32)
        # 每类在均值附近采样一个高斯簇，并加入一点整体偏移让两簇更容易分开。
        cluster = center + CLASS_STD * torch.randn(samples_per_class[class_index], NUM_FEATURES)
        features.append(cluster)
        labels.append(torch.full((samples_per_class[class_index],), class_index, dtype=torch.long))

    x = torch.cat(features, dim=0).to(device)
    y = torch.cat(labels, dim=0).to(device)
    return x, y


def build_model(hidden: int, device: torch.device) -> nn.Sequential:
    """构建 ``2 -> hidden -> hidden -> 2`` 的小型 MLP。"""
    model = nn.Sequential(
        nn.Linear(NUM_FEATURES, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, NUM_CLASSES),
    )
    return model.to(device)


def evaluate(
    model: nn.Sequential, x: torch.Tensor, y: torch.Tensor, criterion: nn.Module
) -> tuple[float, float]:
    """在完整数据集上评估模型，返回 ``(平均损失, 准确率)``。"""
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = float(criterion(logits, y).item())
        accuracy = float((logits.argmax(dim=1) == y).float().mean().item())
    return loss, accuracy


def plot_loss_curve(losses: list[float], path: Path) -> Path | None:
    """把损失曲线画成 PNG 保存。

    matplotlib 不可用时只打印警告，不抛出异常。

    Args:
        losses: 每个 epoch 的平均训练损失。
        path: 输出 PNG 路径。

    Returns:
        成功时返回 ``path``，失败返回 ``None``。
    """
    try:
        import matplotlib

        matplotlib.use("Agg")  # 必须先于 pyplot 导入，保证无显示环境下可用
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - 取决于本机环境
        print(f"[警告] matplotlib 不可用（{exc}），跳过损失曲线绘制。")
        return None

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        epochs = range(1, len(losses) + 1)
        figure, axes = plt.subplots(figsize=(7, 4))
        axes.plot(epochs, losses, color="#2f6fed", linewidth=1.8)
        axes.set_xlabel("epoch")
        axes.set_ylabel("mean training loss")
        axes.set_title("Loss curve (CrossEntropyLoss)")
        axes.grid(True, alpha=0.3)
        figure.tight_layout()
        figure.savefig(path, dpi=144)
        plt.close(figure)
    except Exception as exc:  # pragma: no cover - 取决于本机环境
        print(f"[警告] 损失曲线保存失败（{exc}），已跳过绘图。")
        return None
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="PyTorch 端到端入门演示：造数据 -> 搭 MLP -> 训练 -> 总结 -> 画曲线"
    )
    parser.add_argument("--epochs", type=int, default=200, help="训练轮数（默认 200）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument("--lr", type=float, default=0.01, help="Adam 学习率（默认 0.01）")
    parser.add_argument("--hidden", type=int, default=64, help="隐藏层宽度（默认 64）")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="计算设备，如 cpu / mps / cuda；默认自动选择",
    )
    parser.add_argument("--no-plot", action="store_true", help="不绘制损失曲线")
    parser.add_argument("--quiet", action="store_true", help="只打印最终总结，隐藏逐轮进度")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """脚本入口：跑完整训练流程并打印中文报告，返回进程退出码。"""
    args = parse_args(argv)

    if args.epochs < 1:
        print("[错误] --epochs 必须大于等于 1。")
        return 2
    if args.hidden < 1:
        print("[错误] --hidden 必须大于等于 1。")
        return 2

    if not _PACKAGE_AVAILABLE:
        print("[警告] 未找到 pytorch_learning 辅助包，已启用脚本内置的等价实现。")

    # 1) 解析设备：--device 显式指定优先，自动模式由 get_device 决定。
    try:
        device = get_device(args.device)
    except (RuntimeError, ValueError) as exc:
        print(f"[错误] 无法使用设备 {args.device!r}：{exc}")
        return 2

    # 2) 固定随机种子，保证数据与初始化可复现。
    set_seed(args.seed)

    # 3) 准备数据与模型。
    x, y = build_dataset(device)
    model = build_model(args.hidden, device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    num_batches = (NUM_SAMPLES + BATCH_SIZE - 1) // BATCH_SIZE

    if not args.quiet:
        print("=" * 62)
        print("PyTorch 端到端演示：二分类 MLP")
        print("=" * 62)
        print(f"运行设备    : {device}")
        print(f"随机种子    : {args.seed}")
        print(f"训练轮数    : {args.epochs} | 学习率 {args.lr} | 隐藏层宽度 {args.hidden}")
        print(f"样本数量    : {NUM_SAMPLES} | 每轮批次数 {num_batches}")
        print(f"模型参数量  : {count_parameters(model):,}")
        print("-" * 62)

    # 4) 训练循环。
    start = time.perf_counter()
    losses: list[float] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(NUM_SAMPLES, device=device)
        total_loss = 0.0
        correct = 0
        seen = 0

        for start_index in range(0, NUM_SAMPLES, BATCH_SIZE):
            batch_index = permutation[start_index : start_index + BATCH_SIZE]
            batch_x = x[batch_index]
            batch_y = y[batch_index]

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * batch_x.size(0)
            correct += int((logits.argmax(dim=1) == batch_y).sum().item())
            seen += batch_x.size(0)

        mean_loss = total_loss / seen
        running_accuracy = correct / seen
        losses.append(mean_loss)

        if not args.quiet and (epoch % PROGRESS_EVERY == 0 or epoch == args.epochs):
            print(
                f"第 {epoch:>4d}/{args.epochs} 轮 | 平均损失 {mean_loss:.4f} "
                f"| 实时准确率 {running_accuracy * 100:.2f}%"
            )

    elapsed = time.perf_counter() - start

    # 5) 训练结束后的整体评估（eval 模式，无梯度）。
    final_loss, final_accuracy = evaluate(model, x, y, criterion)

    # 6) 可选：绘制损失曲线。
    curve_path: Path | None = None
    if not args.no_plot:
        curve_path = plot_loss_curve(losses, LOSS_CURVE_PATH)

    # 7) 最终总结。
    print("=" * 62)
    print("训练总结")
    print("=" * 62)
    print(f"  运行设备      : {device}")
    print(f"  模型参数量    : {count_parameters(model):,}")
    print(f"  训练轮数      : {args.epochs}")
    print(f"  最终损失      : {final_loss:.6f}")
    print(f"  最终准确率    : {final_accuracy * 100:.2f}%")
    print(f"  总耗时        : {elapsed:.2f} 秒")
    if curve_path is not None:
        print(f"  损失曲线图    : {curve_path}")
    else:
        print("  损失曲线图    : 已跳过")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
