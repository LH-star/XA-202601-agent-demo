import cv2
import numpy as np
from pathlib import Path
from detection.yolo_backend import YoloDetector
from common.contracts import ImageInput, DetectionRequest, FrameMeta, SensorType, SceneLabel, Split

# 1. 读取你的测试图片（⚠️ 把 "cat.jpg" 换成你的实际图片文件名）
image_path = Path("test_images/cat.1.jpg")
if not image_path.exists():
    print(f"图片不存在: {image_path}")
    print("请确保图片放在 test_images 文件夹下，且文件名正确")
    exit(1)

# 用 OpenCV 读取图片
image = cv2.imread(str(image_path))
if image is None:
    print(f"无法读取图片: {image_path}")
    exit(1)

# OpenCV 默认 BGR，YOLO 需要 RGB，转换一下
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 2. 构造 FrameMeta
meta = FrameMeta(
    frame_id="test_frame",
    image_path=image_path,
    label_path=Path(""),
    sensor_type=SensorType.IR,
    scene_label=SceneLabel.UNKNOWN,
    split=Split.TEST,
    width=image.shape[1],
    height=image.shape[0],
    sha256=None,
    process_version="v1"
)

# 3. 构造图片输入
item = ImageInput(image=image_rgb, meta=meta)

# 4. 设置检测请求参数
request = DetectionRequest(
    frame_id="test_frame",  # ✅ 新增
    trace_id="test_trace",
    conf_threshold=0.25,
    nms_threshold=0.45,
    input_size=(640, 640)
)

# 5. 加载预训练 YOLO 模型
print("正在加载 YOLO 模型...")
detector = YoloDetector(
    weights="yolov8n.pt",
    model_version="v8n",
    detector_id="test_yolo",
    device="cpu"
)

# 6. 执行检测
print("正在检测...")
result = detector.detect(item, request)

# 7. 打印结果
print(f"\n检测到 {len(result.boxes)} 个目标")
for i, (box, score, label) in enumerate(zip(result.boxes, result.scores, result.labels)):
    print(f"  目标{i+1}: 位置{box}, 置信度{score:.2f}, 类别ID{label}")
print(f"推理耗时: {result.inference_time_ms:.2f} ms")

# 8. 在图片上画框并保存结果
if len(result.boxes) > 0:
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    output_path = Path("test_images/result.jpg")
    cv2.imwrite(str(output_path), image)
    print(f"\n检测结果已保存到: {output_path}")
else:
    print("\n未检测到任何目标，没有生成结果图片")