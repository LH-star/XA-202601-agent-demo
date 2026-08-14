import argparse
import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from data_pipeline.dataset import MultiModalManifestDataset
from copy import deepcopy
from scene_understanding.model import build_scene_model


def main():
    # ==================== 1. 解析命令行参数 ====================
    parser = argparse.ArgumentParser(description="训练四类场景分类模型")
    parser.add_argument("--manifest", required=True, help="场景清单文件路径（如 docs/scene_manifest.csv）")
    parser.add_argument("--config", required=True, help="配置文件路径（如 scene_understanding/configs/scene_v1.yaml）")
    parser.add_argument("--output", required=True, help="模型输出目录（如 artifacts/models/scene/scene_v1）")
    parser.add_argument("--seed", type=int, default=20260705, help="随机种子")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖配置文件中的训练轮数（用于 smoke 测试）")
    args = parser.parse_args()

    # ==================== 2. 读取配置文件 ====================
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 确定最终参数：命令行如果传了 --epochs 就覆盖 config 里的值
    epochs = args.epochs if args.epochs is not None else config.get('epochs', 30)
    batch_size = config.get('batch_size', 16)
    learning_rate = config.get('learning_rate', 0.001)

    # ==================== 3. 打印生效配置（方便核对） ====================
    print(f"配置文件: {args.config}")
    print(f"数据清单: {args.manifest}")
    print(f"输出目录: {args.output}")
    print(f"随机种子: {args.seed}")
    print(f"训练轮数: {epochs}")
    print(f"批次大小: {batch_size}")
    print(f"学习率: {learning_rate}")

    # ==================== 4. 固定随机种子 ====================
    torch.manual_seed(args.seed)

    # ==================== 5. 数据预处理（含数据增强） ====================
    transform = transforms.Compose([
        # 第一步：转灰度图（适配模型第一层）
        transforms.Grayscale(num_output_channels=1),
        # 第二步：统一尺寸
        transforms.Resize((224, 224)),
        # 第三步：数据增强（随机翻转 + 随机旋转），提升泛化能力
        transforms.RandomHorizontalFlip(p=0.5),    # 50% 概率左右翻转（场景语义不变）
        transforms.RandomRotation(degrees=10),      # 随机旋转 ±10 度
        # 第四步：转成 PyTorch 张量（0~1）
        transforms.ToTensor(),
        # 第五步：归一化到 [-1, 1]，让模型更好学
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # ==================== 6. 加载数据 ====================
    manifest_path = args.manifest

    full_dataset = MultiModalManifestDataset(
        manifest_path,
        mode="classification",
        transform=transform
    )

    # 根据 split 字段筛选 train / val
    train_indices = [
        i for i, row in enumerate(full_dataset.rows)
        if row.get("split") == "train"
    ]
    val_indices = [
        i for i, row in enumerate(full_dataset.rows)
        if row.get("split") == "val"
    ]

    print(f"训练集: {len(train_indices)} 张")
    print(f"验证集: {len(val_indices)} 张")

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    # num_workers=4：用 4 个小工并行加载图片，让 CPU 不闲着
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4
    )

    # ==================== 7. 创建模型 ====================
    model = build_scene_model(num_classes=4, input_channels=1)

    # ==================== 8. 优化器 + 损失函数 ====================
    # weight_decay 是 L2 正则化，防止模型过拟合
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss()

    # ==================== 9. 最佳模型记录变量 ====================
    best_acc = float("-inf")   # 初始化为负无穷，保证任何正数都能超过它
    best_state_dict = None

    # ==================== 10. 训练循环 ====================
    for epoch in range(epochs):
        # --- 训练阶段 ---
        model.train()
        total_loss = 0
        for batch in train_loader:
            images = batch['image']
            labels = batch['target']

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # --- 验证阶段 ---
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image']
                labels = batch['target']
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        acc = 100 * correct / total if total > 0 else 0
        print(f"Epoch {epoch+1}/{epochs}: Loss={total_loss:.4f}, Val Acc={acc:.2f}%")

        # --- 保存最佳模型（深拷贝锁住权重） ---
        if acc > best_acc:
            best_acc = acc
            best_state_dict = deepcopy(model.state_dict())

        # --- 安全兜底：如果一轮都没保存成功，至少保存当前状态 ---
        if best_state_dict is None:
            best_state_dict = deepcopy(model.state_dict())

    # ==================== 11. 保存最佳模型 ====================
    os.makedirs(args.output, exist_ok=True)
    model_path = os.path.join(args.output, "model.pth")

    if best_state_dict is not None:
        torch.save(best_state_dict, model_path)
        print(f"最佳验证准确率: {best_acc:.2f}%")
        print(f"模型已保存至: {model_path}")
    else:
        raise RuntimeError("训练失败：无法保存模型权重，请检查训练过程是否有误。")

if __name__ == "__main__":
    main()