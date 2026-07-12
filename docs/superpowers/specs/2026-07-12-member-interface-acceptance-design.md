# 成员接口与验收任务完善设计

## 1. 目标

完善同学 3、4、5、6 的接口交付与验收任务，使成员能够从一份任务清单中确认：做什么、代码写在哪里、依赖什么、实现哪个公共接口、交付哪些资源、运行哪些测试，以及怎样通过同学 1 的集成验收。

本次不新增第二份任务分发文档。`docs/issue_backlog.md` 是唯一的任务领取、进度登记和阶段验收入口。

## 2. 文档职责

三份公共文档保持单一职责：

| 文档 | 唯一职责 |
| --- | --- |
| `docs/module_contracts.md` | 定义公共 Contract、Protocol 行为、字段约束、错误和序列化规则 |
| `docs/model_integration_guide.md` | 说明实现代码、权重、配置、指标和 Pipeline 装配位置 |
| `docs/issue_backlog.md` | 说明负责人、周次、依赖、交付物、验收命令、状态和 PR 要求 |

根 README 和模块 README 只提供阅读入口与模块边界，不复制完整任务卡。

## 3. Backlog 结构

保留现有第 1 至第 4 周安排和 Issue 编号。在周计划之前增加“岗位任务卡”章节，每张任务卡包含：

1. 岗位目标和当前 reference 基础；
2. 允许修改与禁止修改的目录；
3. 必须实现的 `common.interfaces` Protocol；
4. Contract 输入、输出和关键限制；
5. 数据、权重、配置、指标与报告位置；
6. 当前阶段任务、依赖与阻塞条件；
7. 最小单元测试和集成测试；
8. 可复制的本地验收命令；
9. PR 必交内容和同学 1 的装配信息；
10. reference 允许范围与正式实现退役条件。

四张任务卡分别覆盖：

- 同学 3：`SceneAnalyzer`、`QualityEstimator`、`DecisionEngine`；
- 同学 4：`Detector`、IR/SAR 检测器、原图坐标恢复和 ONNX 导出；
- 同学 5：在线 `IncrementalSelector`、离线 `IncrementalEvaluator`、Replay/KD 与 New-mAP/KRR；
- 同学 6：ONNX/OM 转换、后端封装、设备 benchmark 与 `DeploymentBenchmarkResult`。

## 4. 统一验收规则

每个岗位按四层验收：

### 4.1 接口验收

- 从 `common.contracts` 导入数据类型，从 `common.interfaces` 导入 Protocol；
- 不复制 dataclass，不新增私有跨模块 JSON；
- 模型私有 tensor、Ultralytics Result、ONNX/ACL 缓冲区不得越过模块边界。

### 4.2 资源验收

- 大权重放在 `artifacts/models/<module>/<model_id>/`，不提交 Git；
- 配置、指标、SHA256、数据版本和复现命令必须提交；
- `configs/model_registry.yaml` 使用仓库相对路径，不记录个人电脑绝对路径。

### 4.3 测试验收

- 测试位于 `tests/test_<module>_*.py`；
- 至少覆盖正常结果、空结果、非法输出或可恢复失败；
- Contract 可由公共安全序列化函数输出为标准 JSON；
- 全量测试不得回归。

### 4.4 集成验收

- 正式实现通过 `PipelineComponents` 注入；
- 模块负责人不得修改 `pipeline/v1_controller.py`；
- 同学 1 能仅替换组件和模型注册配置完成接入；
- reference 结果不得作为正式模型精度或设备性能。

## 5. 状态修正

根据当前仓库事实更新过期状态：

- Contracts v1 已完成；
- CPU V1 reference Pipeline 已完成；
- 场景、决策、正式 IR/SAR 检测、增量算法和 Ascend 部署仍按真实交付状态标记；
- 不因 reference 可运行而把正式模型任务标记为完成。

## 6. README 联动

- 根 `README.md` 将 `docs/issue_backlog.md` 标为唯一任务领取与进度入口；
- `scene_understanding/README.md`、`decision/README.md`、`detection/README.md`、`incremental/README.md`、`deployment/README.md` 增加指向对应岗位任务卡锚点的链接；
- README 不复制验收表，避免状态漂移。

## 7. 文档测试

扩展 `tests/test_collaboration_docs.py`，检查：

- 根 README 明确 backlog 的唯一入口身份；
- backlog 存在同学 3、4、5、6 的岗位任务卡；
- 每张任务卡包含接口、资源、测试、PR 和集成信息；
- 五个模块 README 均链接到相应任务卡；
- Contracts v1 和 CPU V1 reference Pipeline 的状态与当前代码一致。

## 8. 非目标

- 不修改 Contracts v1 或 Pipeline 行为；
- 不实现、训练或伪造任何正式模型；
- 不修改原始数据、数据 split 或现有模型权重；
- 不创建 GitHub Issue，不推送远端，不合并到 `develop`；
- 不提交现有未跟踪架构图。
