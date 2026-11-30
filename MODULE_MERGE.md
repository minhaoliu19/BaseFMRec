# 仅合并新增代码，基线保持原样（2026-11-30）

按用户最新约束，以本轮开始时的工程为基准，只重组新增的兴趣生命周期与分数融合代码。最终 `src` 从 12 个文件减为 10 个。

## 两项合并

| 合并前 | 合并后 | 集中的功能 |
|---|---|---|
| `adaptive_lifecycle.py` + `score_fusion.py` | `score_fusion.py` | 五级生命周期、活跃度、证据衰减、兴趣记忆候选评分、分数校准融合、检查点加载 |
| `train_score_fusion.py` + `server_score_fusion.py` | `server_score_fusion.py` | 评分分支训练、验证选择、两阶段全量流程、断点恢复、冻结后的配对测试、数据集配置与 CLI |

旧的两个新增模块文件已从 `src` 删除，实际代码完整迁入表中目标文件。保留原有类名、函数名、模型内部子模块名和 `state_dict` 参数键；更新测试的导入位置。现有工具通过 `score_fusion` 加载模型，不需要改动。

没有为减少文件数量而合并纯基线模型或数据代码，也没有修改两份 LayerNorm 实现。

## 基线保护范围

以下 8 个文件逐字节保持不变，SHA256 记录在 `MODULE_MERGE.json`：

```text
src/main.py
src/server_train.py
src/model.py
src/fmrec.py
src/full_sequence_data.py
src/utils.py
src/trainer.py
src/stable_optimizer.py
```

它们覆盖纯基线入口、模型、数据、指标、训练与优化器依赖。全部配置文件也保持不变，包括各数据集刚定义的独立初值。原始数据及已有实验输出没有删除或改写。

## 一致性验证

1. 4 个原始新增模块中的 23 个顶层类/函数全部保留。除了指向新模块的导入外，类与函数的 AST 一致；源文件签名清单更新为实际剩余的 10 个运行文件。
2. 固定种子、固定输入的 CPU 对照逐位一致：manual/native 两种基线计算、三项损失、梯度、Adam 状态、更新后权重、基线与融合分数、兴趣状态及兴趣分支梯度。
3. 小规模两阶段训练在标准 Adam 和可选 CPU Adam 下，合并前后的每轮损失、验证指标、选择的 alpha、最佳/最新权重和优化器状态完全一致。计时和源码签名不属于数值对照项。
4. 原工程生成的自有 `state_dict` 格式检查点可以由合并后代码加载，推理分数一致。
5. 60 项 CPU 自动测试通过，包含断点恢复、异常中断回滚、基线冻结、目标隔离、配对评估、配置选择和推理检查。
6. 统一入口及 baseline/fusion 帮助、两个工具帮助运行通过；真实 ML-100K 和 Beauty 的 `--check_data` 运行通过，没有开始正式训练。

以上验证是有边界的代码等价与跑通检查，不是 4090 全量实验或推荐效果提升证据。本机 GPU 排查仍暂停，真实测试集没有新增评估。

## 入口与旧实验

启动入口仍为 `src/main.py`，`baseline`、`fusion` 及所有原有参数保留：

```text
fusion --dataset ml-100k --output runs/fusion_merged_v1 --device cuda --seeds 1997
```

新融合源码的签名会变化，因此新融合实验使用新的输出目录；没有绕过或删除签名保护。已有融合实验若要精确续跑原协议，应继续使用备份版本。纯基线的源文件清单、内容和配置均未改变，在相同环境与参数下，其实验签名不会因本次合并变化。

需要直接导入新增接口时，使用：

```python
from score_fusion import AdaptiveLifecycle, LifecycleScoreHead, FrozenScoreFusion
from server_score_fusion import run_experiment, run_pipeline, validate_fusion_config
```

备份：`D:\CodexWorkSpace\实验论文\BaseFMRec_before_module_merge_20261130.zip`。

对照记录：`D:\CodexWorkSpace\实验论文\module_merge_20261130`。此前的逐行教学文档任务继续保持暂停。
