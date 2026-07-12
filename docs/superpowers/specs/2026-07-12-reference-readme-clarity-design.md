# Reference 与 MVP README 纠偏设计

## 目标

让第一次参与 XA-202601 的成员仅阅读根 README、公共契约文档和自己的模块 README，就能准确判断当前文件属于正式基础、reference 联调实现、正式模型还是待实现内容，并知道 reference 何时可以退役。

## 范围

本次只修改根 `README.md`、七个模块 README 和文档一致性测试。不移动、不删除运行代码，不修改 Contracts v1，不重写 manifest 或数据资产。

涉及模块：

- `data_pipeline/`
- `scene_understanding/`
- `decision/`
- `detection/`
- `incremental/`
- `deployment/`
- `pipeline/`

## 统一状态定义

- **正式基础**：当前架构持续依赖的契约、数据工程、适配层或编排逻辑，不因正式模型接入而删除。
- **reference**：只用于接口联调、CI、Demo 或消融基线，不代表比赛精度或设备性能。
- **正式模型**：由对应岗位训练、评估、登记版本并通过 Pipeline 集成验收的实现。
- **待实现**：目前只有接口或规划，还没有可验证实现。

## README 结构

每个模块 README 必须说明：

1. 当前文件和类的实际作用；
2. 哪些内容正在被 reference Pipeline 使用；
3. 哪些能力尚未完成；
4. reference/MVP 是否保留；
5. 退役或替换需要满足的条件；
6. 业务示例统一从 `common.contracts` 导入公共类型。

## 模块边界

- 数据工程 MVP 已升级为正式数据工程 v1，不作为待删除代码。
- 场景元数据解析与亮区检测器是 reference，不得用于比赛指标。
- 质量统计和规则决策可作为消融基线或 fallback 长期保留，但不得称为学习模型。
- YOLO adapter、后处理、Contracts v1、Pipeline factory 和 V1 编排器属于正式基础。
- 增量 buffer 是在线 reference Selector，不等于 Replay/KD/EWC 增量训练系统。
- 部署模块当前没有 MVP 实现，仍属于待实现。
- `build_v1_demo_pipeline()` 和两个 CLI 是 reference 联调入口，正式模型通过 `PipelineComponents` 接入。

## 统一退役门槛

reference 只有在以下条件全部满足后才能从业务运行路径移除：

1. 正式 Protocol 实现已完成；
2. 单元测试和契约测试通过；
3. 已通过 `PipelineComponents` 注册；
4. 模型资源、版本和数据版本已登记；
5. 正常、空结果和 fallback 集成测试通过；
6. Pipeline 默认装配不再依赖该 reference；
7. README 已更新为真实状态。

仍有测试价值的 reference 应迁入测试夹具或明确的 reference 区，而不是在没有替代实现时直接删除。

## 已知但不在本次处理的问题

`docs/scene_manifest.csv` 和 `docs/incremental_split_manifest.csv` 仍包含 `.worktrees/mvp` 绝对路径。该问题需要单独的数据资产修复 PR，通过数据工具重新生成并验证路径，不在 README PR 中直接替换 CSV 文本。

## 验收

- 所有模块 README 不再示例导入 `common.contracts_v1`；
- 所有模块 README 都包含 reference/MVP 边界和退役条件；
- Decision、Incremental 和 Pipeline 状态描述与代码一致；
- 文档本地链接和 JSON 示例测试通过；
- 全量 `pytest` 通过。
