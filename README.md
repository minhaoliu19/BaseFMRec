# FMRec 与交互顺序兴趣评分实验

本工程保留论文 FMRec 基线和独立兴趣评分方法。原手写 LayerNorm 版本保留，当前融合默认使用原生 LayerNorm；两者浮点运算顺序不同。训练组织支持恢复、全量覆盖和严格数值检查。最新仅新增模块的合并说明见 `MODULE_MERGE.md`，本轮基线文件逐字节不变；此前逻辑检查见 `SERVER_LOGIC_REVIEW.md`，官方代码对照范围见 `PAPER_CODE_AUDIT.md` 和 `PAPER_CODE_AUDIT.json`。

新增 Python 代码的风格规则与复用命令见 `PYTHON_STYLE.md`，配置见 `pyproject.toml` 和 `setup.cfg`。本次 12 个新增文件通过风格检查，60 项 CPU 测试通过；8 个基线及依赖文件保持逐字节不变，核验记录见 `PYTHON_STYLE_AUDIT.json`。

## 入口与环境

实际工程位于 `D:\CodexWorkSpace\BaseFMRec\BaseFMRecCode`，统一入口是 **`src/main.py`**。

```powershell
Set-Location 'D:\CodexWorkSpace\BaseFMRec\BaseFMRecCode'
python src/main.py --help
python src/main.py baseline --help
python src/main.py fusion --help
```

需要 Python 3.10、PyTorch、NumPy、SciPy 和 timm。本机已创建项目专用解释器：

`D:\CodexWorkSpace\BaseFMRec\BaseFMRecCode\.venv-server\Scripts\python.exe`

该环境使用 PyTorch 2.5.1+cu124 与 torchvision 0.20.1+cu124，完整依赖见 `requirements-server-lock.txt`。原来的 `.venv` 缺少依赖，不用于训练；旧 FMRec 解释器保留。本机重启后仍出现 CUDA 异常，升级 PyTorch 和 `--cuda_safe` 均不是稳定性保证。用户已决定暂停本机 GPU 排查，本机只做 CPU 跑通测试，正式全量训练在 RTX 4090 服务器进行。服务器应创建自己的虚拟环境。


```powershell
$py = 'D:\CodexWorkSpace\BaseFMRec\BaseFMRecCode\.venv-server\Scripts\python.exe'
& $py -m unittest discover -s tests -v
# 只校验完整原始数据，不开始训练
& $py src/main.py fusion --check_data --output runs\data_check
# 4090 服务器纯基线，与融合使用相同的 native 数值实现
& $py src/main.py baseline --config configs\server_native128.json --output runs\baseline_4090_reviewed --device cuda --seeds 1997
# 4090 服务器两阶段全量流程；本机不执行该正式训练
& $py src/main.py fusion --output runs\fusion_4090_reviewed --device cuda --seeds 1997 1998 1999
```

服务器 PowerShell 启动方式：

```powershell
.\Run-FullScoreFusion.ps1 -Python '.\.venv-server\Scripts\python.exe' -Output 'runs\fusion_4090_reviewed' -Seeds 1997,1998,1999
```

默认只做验证集选择。全部 seed 选择冻结后，在**相同命令和输出目录**增加 `--evaluate_test`（PowerShell 包装器为 `-EvaluateTest`），才执行配对测试。新配置或新源码需使用新的输出目录。训练在完整 epoch 边界保存恢复状态；相同命令可恢复，异常 batch 不跳过、NaN/Inf 不替换。

## 当前方法

- 基线：官方流匹配、推荐分类及历史重建三项损失，128 维、4 层、30 步 Euler；当前融合默认 `configs/server_native128.json`。原手写归一化配置 `configs/server_paper128.json` 保留供对照。
- 第二阶段：冻结全部 FMRec 参数，仅训练独立兴趣评分分支。候选与各兴趣记忆余弦匹配，经加权 log-sum-exp 聚合；两路分数校准后融合，`alpha` 仅由验证集选择。`alpha=0` 对真实物品分数严格退回 FMRec。
- S0—S4 状态机只使用可见交互顺序。连续同兴趣访问的证据从首次 1 逐渐衰减，在学习上限处精确为 0；不会事后把未知的短段最后一次置零。
- 初次晋升需要更多证据、活跃度和独立访问段；降级后恢复使用更低门槛。记录历史最高级别、当前活跃度、升降级与恢复次数；最终权重随级别和活跃度增加。
- 状态机连续参数、衰减上限和幂次使用代理梯度训练。不会强制每级人数相等，也不能保证避免兴趣路由集中；应通过诊断观察实际分布。现在按 `--dataset` 自动选择 `configs/score_fusion_<dataset>.json`；通用配置 `configs/score_fusion_server.json` 保留供显式选择。
- 新服务器配置显式设置 `activity_source=raw`：实际访问更新活跃度，达到上限后为零的折扣证据用于晋升/恢复。旧配置缺失该字段时保留 `evidence` 行为，避免旧检查点被重新解释。

`src/score_fusion.py` 集中当前状态机、独立候选打分与校准融合，不继承旧表示注入或旧状态机。`src/server_train.py` 保留原纯基线训练；`src/server_score_fusion.py` 集中评分分支训练、两阶段流程、验证选择及冻结规则。

## 数据与诊断

保留 `datasets` 的全部原始数据、划分和时间戳恢复结果，当前训练只读取 `dataset.pkl`，不使用时间戳。tokens 取最近 50 次行为，兴趣分支重放完整可见前缀；训练/验证目标不进入对应历史，测试历史包括已观察的验证行为。Yelp 的 0 起始真实物品 ID 只在加载时整体加 1，源文件不改。

`tools/predict_score_fusion.py` 加载已选检查点进行推荐；`tools/inspect_adaptive_lifecycle.py` 导出给定可见历史的状态、活跃度和事件权重。二者的 `--help` 给出参数；内部物品 ID 从 1 开始。

旧注入式生命周期、旧调参/快速对比脚本、旧时间戳恢复工具、重复说明与无关测试已从工程移出，清单与工程外备份位置见 `CLEANUP_MANIFEST.json`。数据与本地环境保留。旧状态机检查点需使用备份代码；清理后的参数结构已精简，不能直接恢复旧分支。

最新 54 项 CPU 自动检查通过；22 个 Python 文件完成语法检查，4 个数据集加载/结构/ID 检查通过，两名真实 ML-100K 用户完成两个训练阶段及验证选择。未完成 4090 正式训练或真实测试集性能评估；这些检查不构成效果提升或 GPU 稳定性证据。历史清理阶段的验证记录保留在各审计文件中。

## CUDA 训练故障与本次修复

原命令已经成功启动，错误发生在纯 FMRec 基线训练，尚未进入兴趣评分分支。旧、新 PyTorch 默认 CUDA 路径均复现了非有限值或非法指令；Windows NVIDIA 日志记录了同类非法指令事件。不能据此唯一判定驱动、库或物理硬件故障。

新解释器配合 `--cuda_safe` 使用同步执行、关闭 addmm Lt、关闭内核缓存并提前加载内核，已完成连续两轮全量训练，每轮 190 batch/97171 样本及 943 用户验证。仅同步执行和关闭 Lt 不足以稳定复现，所以没有将这两个开关自动作为修复。当前选项在 CUDA 初始化前设置，全部执行设置写入实验签名，基线和融合必须保持相同设置。

前述两轮通过仅为历史检查，之后已再次复现错误；`--cuda_safe` 未彻底修复本机 CUDA 故障。旧输出保留故障记录，不能混用源码/环境签名。没有跳过样本或替换 NaN，真实测试集未评估。


## 2026-11-30 代码逻辑审查

新增 `tests/test_logic_review.py`，修复配置有限性、NumPy 历史拼接、目录映射身份校验、备用导数及数值错误检查等问题；41 项针对性测试通过。逐文件讲解与排错报告已保存到桌面 `BaseFMRec_逐文件代码讲解与排错报告_20261130.md`，项目内审计索引见 `PYTHON_LOGIC_AUDIT.json`。两个备用导数的修正不影响当前主路径计算，原始数据与默认模型/训练参数不改。旧检查点没有新增映射指纹时只能保留较弱的兼容检查。源码已变，后续实验需新输出目录。

注意：用户在启用 CUDA 规避选项后仍再次出现损失发散，前述规避设置不是稳定性保证。本次未重新开展全量训练，尚未确定此前 NaN 的唯一根因。


## 更新：Adam 更新后权重非有限的定位（2026-11-30）

本次已捕获手写 LayerNorm 在 CUDA 上的反向结果与 CPU 参考严重不一致；随后还出现 GPU 状态检查与 CPU 副本不一致。不能把此前两轮通过或 `--cuda_safe` 当作 GPU 稳定性保证，也不能仅凭此断言物理显卡损坏。完整证据见 `NUMERICAL_FAILURE_DIAGNOSIS.json`。

代码补充了 Adam 状态有限性/非负性检查、CPU 复核和失败现场保存，避免只检查权重而让已溢出的优化器状态继续传播。异常目录会生成 `numerical_failure.json` 及尽可能保存的 `numerical_failure_snapshot.pt`；快照仅用于诊断，禁止作为恢复检查点。

`server_paper128.json` 明确保留 `layer_norm_impl=manual`；新增 `server_native128.json` 使用数学等价、epsilon 不变的原生 LayerNorm。`fusion` 及 PowerShell 包装器默认选择 native 配置，旧检查点缺少该字段时按 manual 加载。此修改不是已验证的完整 GPU 修复。基线与融合必须使用相同配置；如需纯基线对照，使用 `baseline --config configs/server_native128.json`。

当前本机建议用 CPU 绕开不可靠 CUDA 计算，启动参数示例（不会由文档自动执行）：

```text
fusion --baseline_config configs/server_native128.json --output runs/fusion_cpu_native --device cpu --threads 4 --seeds 1997
```

不要继续复用 `fusion_v3_reviewed`：源码/配置已有变化。CPUAdam 可同时应用于两个训练阶段，但不能修复 GPU 前向/反向错误。没有更改模型规模、三项损失、epsilon、学习率，没有新增基线裁剪、跳过样本或替换非有限值。Windows 已由用户重启，本机 CUDA 异常仍复现；按用户要求暂缓底层排查，未重装驱动。

## 更新：服务器实验逻辑审查

本轮修复活跃度与证据衰减混用、两个阶段最佳模型与恢复状态错位、恢复历史记录落后，以及不匹配启动提前改写环境说明的问题。`latest.pt` 现在包含不可变最佳模型快照，恢复时按已提交状态重建 `best.pt` 和历史记录，文件体积会增加。54 项测试及两用户真实数据 CPU 集成检查通过；数据文件 22 项哈希未变。详细范围、模型限制、四个数据集统计和服务器启动步骤见 `SERVER_LOGIC_REVIEW.md`。

## 按数据集设置生命周期初值

`fusion --dataset amazon_beauty` 等命令会自动选择对应的独立配置，连续参数仍在第二阶段学习。ML-100K 初始门槛保留 4/8/12；Beauty、Steam、Yelp 提供较宽松的候选初值，尚未经过效果验证。支持 `--promote 2 3 5 --degrade_gap 5 --recovery_ratio 0.25` 覆盖初值，以及 `--fusion_config` 指定完整 JSON。改变初值需使用新输出目录。

最新 60 项 CPU 测试通过；可学习参数与固定整数条件的区别、配置优先级和启动示例见 `DATASET_LIFECYCLE_CONFIG.md`。本次没有运行新的正式实验，不能把候选初值称为最佳参数。

## src 目录清理

首次清理将推理工具移至 `tools/predict_score_fusion.py`。后续只合并新增模块，当前 `src` 保留 10 个实验运行模块：8 个基线及其依赖文件原样保留，另有兴趣评分与融合实验两个模块。正式训练、评估不依赖 `tools` 或 `tests`。迁移与一致性验证见 `MODULE_MERGE.md`，首次清理记录见 `SRC_CLEANUP.md`。
