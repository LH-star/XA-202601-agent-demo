import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from data_pipeline.dataset import MultiModalManifestDataset

def main():
    parser = argparse.ArgumentParser(description="训练四类场景分类模型")
    parser.add_argument("--manifest", required=True, help="场景清单文件路径（如 docs/scene_manifest.csv）")
    parser.add_argument("--output", required=True, help="模型输出目录（如 artifacts/models/scene/scene_v1）")
    parser.add_argument("--seed", type=int, default=20260705, help="随机种子")
    args = parser.parse_args()

    # 固定随机种子
    torch.manual_seed(args.seed)

    print(f"数据清单: {args.manifest}")
    print(f"输出目录: {args.output}")
    print(f"随机种子: {args.seed}")

    # 数据预处理
    transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  # 转为单通道灰度图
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

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    from torchvision.models import resnet18
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 4)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    epochs = 30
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
            best_state_dict = model.state_dict().copy()

    # 保存最佳模型到输出目录
    os.makedirs(args.output, exist_ok=True)
    model_path = os.path.join(args.output, "model.pth")
    torch.save(best_state_dict, model_path)
    print(f"最佳验证准确率: {best_acc:.2f}%")
    print(f"模型已保存至: {model_path}")

if __name__ == "__main__":
    main()