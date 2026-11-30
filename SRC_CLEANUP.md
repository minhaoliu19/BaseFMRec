# src 目录清理结果（2026-11-30）

后续更新：只合并新增生命周期/评分训练模块后，当前 `src` 为 10 个文件，基线及依赖 8 个文件完全不变，见 `MODULE_MERGE.md`。以下保留首次从 13 个清理到 12 个的历史记录。

清理前检查 `src` 下全部 13 个 Python 文件及项目导入关系，没有发现独立的 `test_*.py`、GPU 压力测试或快速效果筛查脚本。单元测试位于独立的 `tests` 目录，本次没有删除保证实验正确性的测试。

移出 `src` 的文件只有一个：

```text
src/predict_score_fusion.py → tools/predict_score_fusion.py
```

它是加载已训练模型并为手工历史输出推荐的推理工具，不参与正式训练或论文评估。保留在 `tools` 后删除了旧的 `src` 副本，修正工具自身的导入路径和测试引用。`recommend`、`main` 两个函数的 AST 保持一致。新调用方式为 `python tools/predict_score_fusion.py --help`。

## 保留的 12 个文件

| 文件 | 不能作为测试文件删除的原因 |
|---|---|
| `main.py` | 正式 baseline/fusion 启动入口 |
| `model.py` | FMRec 嵌入、三项损失和模型接口 |
| `fmrec.py` | FMRec 网络、流路径训练和生成积分 |
| `utils.py` | 验证/测试历史构造和完整历史拼批 |
| `full_sequence_data.py` | 全量训练前缀惰性索引和 ID 规范化 |
| `trainer.py` | 正式全目录 HR/NDCG 指标 |
| `server_train.py` | 纯基线训练、验证选择、恢复和数值检查 |
| `server_score_fusion.py` | 两阶段正式实验与冻结后配对评估 |
| `train_score_fusion.py` | 独立评分分支训练和验证选权重 |
| `score_fusion.py` | 兴趣候选打分、校准融合和检查点加载 |
| `adaptive_lifecycle.py` | 本次研究的交互顺序状态机 |
| `stable_optimizer.py` | 正式入口支持的可选 CPU Adam，实现被两个训练阶段直接导入；默认服务器仍用标准 Adam，它不是测试脚本 |

这 12 个模块全部从 `main.py` 的调用链可达，没有任何模块依赖 `tests` 或 `tools`。因此不能继续按“名字不像论文文件”直接删除。

## 对实验的影响与验证

- **目录清理本身**没有改动这 12 个正式运行文件的内容；通过逐文件哈希核验。推理工具原本也不在正式实验的源文件签名列表中。
- 配套修复了测试导入；清理后 60 项 CPU 自动测试通过，包括完整两阶段、断点恢复、冻结检查、指标和推理一致性测试。
- `tools/predict_score_fusion.py --help` 运行通过；项目 Python 文件语法检查通过。
- 四个真实数据集的正式 CLI `--check_data` 运行通过，没有开始训练或评估真实测试集。
- 原始数据和已有 `runs` 输出不做删除。数据文件在部署时再次核验哈希。

上一条请求的“按数据集独立初始化”功能同时保留，详见 `DATASET_LIFECYCLE_CONFIG.md`。这项配置功能与目录清理是两项变更：不同数据集的新候选初值可能改变训练结果；不能把它们当成经过验证的最优值。更换配置或正式源码后应使用新输出目录。

清理前备份：`D:\CodexWorkSpace\实验论文\BaseFMRec_before_dataset_profiles_20261130.zip`。其中保留了原始 `src/predict_score_fusion.py`，可供恢复。逐行教学文档任务仍保持暂停。
