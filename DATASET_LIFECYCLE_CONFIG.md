# 按数据集初始化与训练中学习兴趣状态参数

四个数据集不需要共用晋升条件。现在 `fusion --dataset <名称>` 自动读取 `configs/score_fusion_<名称>.json`。每次训练创建该数据集自己的模型和参数，不跨数据集共享学习结果。

下面是新增的**未经效果调优的初始化候选**，用于验证起步，不是论文结论或最佳参数。数值根据训练历史长短设置较宽松/严格的起点，未用真实测试集挑选。

| 数据集 | 初始 S1→S2 / S2→S3 / S3→S4 证据门槛 | 初始连续低活跃降级耐心 | 首次晋升所需访问段数 |
|---|---|---|---|
| ML-100K | 4 / 8 / 12 | 8 | 1 / 2 / 2 |
| Beauty（`amazon_beauty`） | 1.5 / 2.5 / 4 | 4 | 1 / 1 / 2 |
| Steam | 2 / 3.5 / 5 | 6 | 1 / 1 / 2 |
| Yelp | 3 / 5 / 8 | 8 | 1 / 2 / 2 |

这些是折扣与衰减后的有效证据门槛，不是“浏览 1.5 次”。每次升降级会清空该阶段的累计证据，因此 4/8/12 也不是一条累计原始交互计数轴上的三个边界。短期重复访问达到上限后仍然贡献 0 晋升证据；较宽松的候选配置也没有取消不同访问段要求。

四个候选配置保持同一 FMRec 骨干，以及相同的评分分支规模、学习率和训练预算。只改变生命周期初始条件，便于在每个数据集内部进行一致的消融。

## 参数如何调整

| 参数 | 初始化位置 | 第二阶段能否通过梯度更新 |
|---|---|---|
| 三个晋升门槛 | `promote` | 是；正增量参数化保持严格递增且第一个大于 1 |
| 连续低活跃降级耐心 | `degrade_gap` | 是；保持大于 1 |
| 降级后的恢复证据比例 | `lifecycle_options.recovery_ratio` | 是；保持在 0 和 1 之间，使恢复证据门槛低于首次晋升 |
| 晋升活跃度门槛 | `lifecycle_options.activity_up` | 是；有序参数化保持递增 |
| 降级活跃度比例、恢复活跃度比例 | `down_ratio`、`recovery_activity_ratio` | 是 |
| 证据上限、衰减幂次 | `burst_cap`、`burst_power` | 是；整数上限使用代理梯度 |
| 活跃度/证据记忆长度、活跃度尺度和幂次 | `activity_horizon`、`evidence_horizon`、`activity_scale`、`activity_power` | 是 |
| 首次/恢复所需访问段数 | `fresh_bursts`、`recovery_bursts` | 否；当前是配置中的整数条件 |
| 访问段重置间隔、最低停留步数 | `burst_reset_gap`、`min_dwell` | 否；当前是配置中的整数条件 |

连续参数原本就已注册为 `nn.Parameter`，并被第二阶段优化器更新；本次没有添加另一套损失，也没有改变 FMRec 的训练方式。优化器使用评分分支配置中的 `lr`。硬状态前向仍执行离散规则，反向使用软代理，因此可能出现弱梯度或零梯度，不能保证初始条件不合适时必定自己学好。

当前同一数据集内的用户和兴趣共享一组规则参数，并非每个用户各有一套阈值。每个样本仍从自己的完整可见历史重放状态，batch 顺序不改变状态。

## 使用方式与优先级

自动选择 Beauty 初始化；在 IDE 中选 `src/main.py`，程序参数可填写：

```text
fusion --dataset amazon_beauty --output runs/beauty_profile_v1 --device cuda --seeds 1997
```

直接覆盖最常用的初始条件：

```text
fusion --dataset amazon_beauty --promote 2 3 5 --degrade_gap 5 --recovery_ratio 0.25 --output runs/beauty_profile_v2 --device cuda --seeds 1997
```

例如运行期间门槛可能由 2/3/5 学成别的有序值，不会被命令行强行固定。初值和学得值分别保存，不能把初值表当作训练结果。

需要修改访问段数或其他参数时，复制配置文件，修改后显式指定：

```text
fusion --dataset amazon_beauty --fusion_config configs/my_beauty.json --output runs/beauty_custom_v1 --device cuda --seeds 1997
```

优先级为：**命令行覆盖 > 显式指定的完整 JSON > 按数据集选择的完整 JSON**。显式 JSON 会完全替代默认数据集文件，不做隐式合并。原来的通用配置 `configs/score_fusion_server.json` 保留，可显式指定以恢复共用的 4/8/12 初值。

PowerShell 包装器默认也按 `-Dataset` 自动选择；显式配置通过 `-FusionConfig` 指定。

```powershell
.\Run-FullScoreFusion.ps1 -Dataset amazon_beauty -Output runs\beauty_profile_v1 -Seeds 1997
```

只检查选择的配置和完整数据、不开始训练：

```text
fusion --dataset amazon_beauty --check_data --output runs/beauty_profile_check
```

输出的 `data_audit.json` 会写入 `fusion_config_source`、`fusion_initial_config`。正式运行的 `protocol.json` 记录最终生效的初始配置；`history.json` 中的 `lifecycle_last_validation_batch` 记录各 epoch 学得的门槛、恢复门槛和活跃度参数摘要；完整学得参数在检查点中。

## 实验边界

- 配置文件只在启动时读取；运行中修改 JSON 不会热更新。连续参数在训练 step 内通过梯度变化。
- 更换初值或配置要使用新输出目录，不能篡改已有实验签名后继续；正常断点恢复则加载检查点中的学得参数。
- 比较候选初值、访问段数或学习率只使用验证集；冻结之后才评估真实测试集。不同候选应保持相同数据、划分、种子及基线训练条件。
- 稀疏历史可能没有足够证据达到 S4。独立配置降低不合理门槛的风险，但不会强制各级人数相同，也不能保证正收益。
- 60 项 CPU 测试通过，覆盖数据集选择、覆盖优先级、非法参数、可学习参数更新、单一访问段不直接成熟，以及原有两阶段/恢复测试。没有新增正式训练或真实测试集评估；本机 GPU 排查继续暂停。
