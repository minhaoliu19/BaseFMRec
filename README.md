# FMRec / NFGCL：本机与服务器统一入口

统一实验入口：工程根目录的 `main.py`。直接运行默认启动最佳方案，并自动创建新的输出目录。
可选子命令：`best`、`baseline`、`fusion`（旧生命周期）。本次交付固定历史内部审计平均值最高的
无前5名保护版本，不重新搜索窗口或融合参数。

## 服务器运行

Windows＋RTX4090完整说明见 [SERVER_RUN.md](SERVER_RUN.md)。

```powershell
& .\.venv-server\Scripts\python.exe -B main.py server --device cuda --dataset ml-100k --seeds 1997 1998 1999 --output runs/server_ml100k_01
```

服务器默认全用户、全部原训练前缀、仅验证、不重测旧正式测试；原main默认CPU裁剪行为保留。

## 本机启动

解释器：`D:\CodexWorkSpace\BaseFMRec\BaseFMRecCode\.venv-server\Scripts\python.exe`。
建议工作目录：`D:\CodexWorkSpace\BaseFMRec\BaseFMRecCode`；数据和配置默认按
脚本位置定位，即使在 PyCharm 中使用其他工作目录也能找到。

```powershell
& .\.venv-server\Scripts\python.exe -B main.py `
  --output runs/best_window_01 --seed 1997 --budget_minutes 60 --threads 4
```

PyCharm：脚本路径选 `main.py`，解释器选 `.venv-server`；
参数可以留空；默认CPU、128用户、60分钟预算、4线程、种子1997。
也可填写 `--output runs/best_window_01 --seed 1997 --budget_minutes 60 --threads 4`。
新实验使用新输出目录。完成后看 `runs/best_window_01/run/verification_result.json`。
`--resume` 只允许同一源码、配置、划分、种子、线程和预算的完整epoch恢复。
预算是在epoch边界检查的软上限，不能中途丢弃batch，极小预算也需完成首个epoch。

仅检查数据、参数和派生划分，不训练：

```powershell
& .\.venv-server\Scripts\python.exe -B main.py `
  --output runs/best_preflight_01 --check_only
```

小型跑通检查（默认8用户、16维、每阶段最多2epoch，不代表效果实验）：

```powershell
& .\.venv-server\Scripts\python.exe -B main.py `
  --output runs/best_smoke_01 --smoke --budget_minutes 2
```

## 固定算法

1. 原始ML-100K只读取train，用固定抽样种子1997选128名用户。
2. 每人取最后80次训练交互，去掉最后4次，再留末2次作为开发及内部审计目标。
   原验证与正式测试目标不用；1682目录不裁剪，训练前缀5861条。
3. 训练纯FMRec；训练NFGCL图表示；冻结FMRec后训练GraphFMRec图残差适配器。
4. 标准化GraphFMRec与NFGCL全目录分数，以0.05图分数权重融合。
5. 图嵌入聚8个潜在类别，只读预测前最近10次交互，计算平滑类别概率。
6. 在Top100中保留归一化分数间隔，用0.75窗口权重重排；不保护前5名。

配置在 `configs/best_window.json`。新入口刻意校验固定配方，不支持把它改成
其他算法后仍叫“最佳历史版本”。`--users`、`--max_train`、`--holdout_offset`、
`--selection_seed` 可以修改裁剪，但此时不能直接对比原历史绝对指标。
`--seed` 只改模型初始化，默认用户组保持固定，避免换种子时偷偷换人。

历史A组3种子内部审计均值：FMRec HR20/NDCG20=8.593750%/3.147385%；
本无保护参考=16.666667%/6.251027%。它是回顾性消融参考，已经看过相关审计，
不能冒充新独立测试赢家。当前源码包含后续兼容扩展，重新训练还受CPU、版本、
epoch预算影响，不承诺逐位复现历史指标。没有新的正式测试或4090全量结论。
图采用离线训练集先验；NFGCL含本工程正例掩码扩展，并非作者完整工程严格复现。

## 目录与清理

- `src/`：8个受保护基线文件、最佳方案的2个运行模块，以及受保护main的
  旧fusion分支必需的2个模块；基线代码逐字节不改。
- 根目录 `main.py`：日常统一入口；固定方案启动代码已从tools合并至此。
- `tools/verify_window_seed.py`：新入口直接复用的训练、冻结评分与条件审计实现。
- `tools/predict_score_fusion.py`：保留的旧推理入口，兼容旧模型及现有回归检查。
- `tests/`：保留运行相关的回归检查。
- `configs/`：原7份配置不变，另加best_window.json。
- `datasets/`、`runs/`、解释器、Git及历史检查点不清理。

已完成的开发搜索工具 `run_semantic_window.py`、`calibrate_window_weight.py`
及其专用测试移出主工程，保存到工程外备份；旧搜索结果和源码快照继续保留。
不从复杂运行模块中机械删除旧开关，以免损坏旧检查点或恢复流程。

旧 `src/main.py baseline` 仍是基线入口；`src/main.py fusion` 是旧生命周期
方案，不是本次最佳窗口版本。请使用上面明确的新入口。

## 统一入口的三种调用

```powershell
& .\.venv-server\Scripts\python.exe -B main.py
& .\.venv-server\Scripts\python.exe -B main.py best --help
& .\.venv-server\Scripts\python.exe -B main.py baseline --help
& .\.venv-server\Scripts\python.exe -B main.py fusion --help
```

根目录main.py负责统一启动；src/main.py继续作为受保护的旧分发依赖，不改其内容。
