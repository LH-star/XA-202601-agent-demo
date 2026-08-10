import argparse
import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from data_pipeline.dataset import MultiModalManifestDataset
from copy import deepcopy

def main():
    parser = argparse.ArgumentParser(description="训练四类场景分类模型")
    parser.add_argument("--manifest", required=True, help="场景清单文件路径（如 docs/scene_manifest.csv）")
    parser.add_argument("--config", required=True, help="配置文件路径（如 scene_understanding/configs/scene_v1.yaml）")
    parser.add_argument("--output", required=True, help="模型输出目录（如 artifacts/models/scene/scene_v1）")
    parser.add_argument("--seed", type=int, default=20260705, help="随机种子")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖配置文件中的训练轮数")
    args = parser.parse_args()

    # 读取配置文件
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 确定最终参数（命令行覆盖配置文件）
    epochs = args.epochs if args.epochs is not None else config.get('epochs', 30)
    batch_size = config.get('batch_size', 16)
    learning_rate = config.get('learning_rate', 0.001)

    # 打印生效配置
    print(f"配置文件: {args.config}")
    print(f"数据清单: {args.manifest}")
    print(f"输出目录: {args.output}")
    print(f"随机种子: {args.seed}")
    print(f"训练轮数: {epochs}")
    print(f"批次大小: {batch_size}")
    print(f"学习率: {learning_rate}")

    # 固定随机种子
    torch.manual_seed(args.seed)

    # 数据预处理
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    manifest_path = args.manifest

    full_dataset = MultiModalManifestDataset(
        manifest_path,
        mode="classification",
        transform=transform
    )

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

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    from torchvision.models import resnet18
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 4)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0
    best_state_dict = None

    for epoch in range(epochs):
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

        if acc > best_acc:
            best_acc = acc
            best_state_dict = deepcopy(model.state_dict())

    # 保存最佳模型
    os.makedirs(args.output, exist_ok=True)
    model_path = os.path.join(args.output, "model.pth")
    torch.save(best_state_dict, model_path)
    print(f"最佳验证准确率: {best_acc:.2f}%")
    print(f"模型已保存至: {model_path}")

if __name__ == "__main__":
    main()