import argparse
import json
import os
import torch
import torch.nn as nn
import hashlib
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from data_pipeline.dataset import MultiModalManifestDataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from collections import defaultdict

def main():
    parser = argparse.ArgumentParser(description="评估四类场景分类模型")
    parser.add_argument("--manifest", required=True, help="场景清单文件路径（如 docs/scene_manifest.csv）")
    parser.add_argument("--model", required=True, help="模型目录路径（如 artifacts/models/scene/scene_v1）")
    parser.add_argument("--output", required=True, help="评估 JSON 输出路径")
    args = parser.parse_args()

    print(f"数据清单: {args.manifest}")
    print(f"模型目录: {args.model}")

    # 数据预处理（与训练时一致）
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

    test_indices = [
        i for i, row in enumerate(full_dataset.rows)
        if row.get("split") == "test"
    ]
    print(f"测试集: {len(test_indices)} 张")

    test_dataset = Subset(full_dataset, test_indices)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 加载模型
    from scene_understanding.model import build_scene_model, load_scene_weights
    model = build_scene_model(num_classes=4, input_channels=1)

    model_path = os.path.join(args.model, "model.pth")
    model.load_state_dict(load_scene_weights(model_path, device="cpu"))
    model.eval()

    # 推理
    all_labels = []
    all_preds = []
    sensor_types = []
    scene_labels = []

    with torch.no_grad():
        for batch in test_loader:
            images = batch['image']
            labels = batch['target']
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_labels.extend(labels.numpy().tolist())
            all_preds.extend(predicted.numpy().tolist())
            sensor_types.extend(batch.get('sensor_type', ['UNKNOWN'] * len(labels)))
            scene_labels.extend(batch.get('scene_label', ['UNKNOWN'] * len(labels)))

    # 计算指标
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    conf_matrix = confusion_matrix(all_labels, all_preds)

    print(f"\n测试集准确率: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print("混淆矩阵:")
    print(conf_matrix)

    # 按 sensor×scene 分组统计（含准确率）
    sensor_scene_metrics = {}
    sensor_scene_data = defaultdict(lambda: {"correct": 0, "total": 0})

    for i, (sensor, scene) in enumerate(zip(sensor_types, scene_labels)):
        if i < len(all_preds):
            key = f"{sensor}_{scene}"
            sensor_scene_data[key]["total"] += 1
            if all_labels[i] == all_preds[i]:
                sensor_scene_data[key]["correct"] += 1

    print("\n按 sensor×scene 分组指标:")
    for key, stats in sorted(sensor_scene_data.items()):
        acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0.0
        sensor_scene_metrics[key] = {
            "support": stats["total"],
            "accuracy": acc
        }
        print(f"  {key}: support={stats['total']}, accuracy={acc:.4f}")

    # 保存评估结果
    # 在保存 JSON 之前，动态计算 SHA256
    model_path = os.path.join(args.model, "model.pth")
    with open(model_path, "rb") as f:
        file_bytes = f.read()
        sha256_hash = hashlib.sha256(file_bytes).hexdigest()
    print(f"实际权重 SHA256: {sha256_hash}")
    
    results = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "confusion_matrix": conf_matrix.tolist(),
        "sensor_scene_metrics": sensor_scene_metrics,
        "model_version": "scene_v1",
        "data_version": "base_split_v1",
        "sha256": sha256_hash,
        "test_samples": len(all_labels),
        "classes": ["air", "sea", "urban", "forest"]
    }

    output_path = args.output
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"\n评估结果已保存到 {output_path}")

if __name__ == "__main__":
    main()
