# 数据修订记录

## 2026-07-02 人工标签修订

用户确认以下标签由项目成员人工修改：

- `ir_r1_base_urban_000039.txt`
- `ir_r1_base_urban_000048.txt`

2026-07-05只读审计后的数据基线：

- 图片：750
- 标签：750
- 目标框：2957
- soldier：619
- small_aircraft：699
- warship：702
- tank：937
- IR：540
- SAR：210
- 尺寸：全部640×512

后续划分、训练和评估以该修订后基线为准。原始比赛说明中的2956框统计不再作为当前工作目录的验收值。

## 2026-08-22 R2 Incremental Round 1 官方数据审计

官方增量训练数据包 `datasets_r2_inc_train` 已到达。只读审计结果如下：

- 图像：140；标签：140；目标框：1006；无坏图、缺标签、空标签、类别越界或明显 bbox 越界。
- IR：100；SAR：40；场景为 sea 70、urban 35、forest 35；尺寸全部 640x512。
- 类别：0 soldier、1 small_aircraft、2 warship、3 tank、4 patrol_boat、5 armored_vehicle。
- 框分布：warship 70、tank 65、patrol_boat 419、armored_vehicle 452；soldier 和 small_aircraft 在该轮没有标注框。

该包仅用于 `incremental_round_1`。训练只能使用其中新类 4/5 的标注视图，不得使用 base 图像或标签；后续官方测试数据尚未发放。
