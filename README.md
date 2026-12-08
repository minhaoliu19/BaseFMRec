# FMRec与NFGCL窗口方案（清理版）

保留历史裁剪实验表现最好的固定组合：GraphFMRec图残差适配器、NFGCL分数融合、窗口类别概率重排。
全量服务器收益尚未验证；历史最佳结果来自已观察的开发/内部审计，不能当独立测试收益。

本次服务器交付分支为`Dev2_NFGCL`。首次安装、GPU微型检查、全量训练及恢复步骤见[SERVER_RUN.md](SERVER_RUN.md)。

## 启动

```powershell
# 服务器：全量ML-100K，三个随机种子，默认只使用原验证集
& .\.venv-server\Scripts\python.exe -B src/experiments/main.py server --device cuda --dataset ml-100k --seeds 1997 1998 1999 --output runs/server_clean_ml100k_01

# 原纯FMRec入口（文件未改）
& .\.venv-server\Scripts\python.exe -B src/main.py baseline --help

# 本机：不填参数运行128用户历史配方，CPU，60分钟预算
& .\.venv-server\Scripts\python.exe -B src/experiments/main.py
```

PyCharm新增实验入口为src/experiments/main.py，服务器参数填写server及后续参数。
仅保留best（默认）和server两个模式；verification.py是best使用的内部引擎，不是另一个日常启动入口。
src/main.py保留原始字节和baseline模式；其中旧fusion提示仍在，但其旧生命周期实现已归档，不再使用该模式。
服务器安装、检查、恢复和消融详见[SERVER_RUN.md](SERVER_RUN.md)。

## 最佳方案使用的文件

以下路径均相对本工程；各包的__init__.py保留用于包导入。

| 文件 | 职责 | 服务器是否使用 |
|---|---|---|
| src/experiments/main.py | 独立新增实验入口 | 是 |
| src/experiments/server.py | 全量数据、阶段调度、多种子、恢复、输出锁 | 是 |
| src/experiments/training.py | 图训练、适配器训练、评分及随机流保护；从原cropped.py原样提取5个函数 | 是 |
| src/graph/nfgcl.py | 用户物品图、NFGCL及已知正例掩码 | 是 |
| src/adapter/graph_fmrec.py | 冻结FMRec的图残差适配器 | 是 |
| src/fusion/scoring.py | 每用户分数标准化、两路加权融合 | 是 |
| src/interest/categories.py | 从图物品向量聚类8个潜在类别 | 是 |
| src/interest/window.py | 最近10次交互类别概率、Top100重排 | 是 |
| src/evaluation/ranking.py | 六项指标、目标排名、Top20进出统计 | 是 |
| src/evaluation/streaming.py | 分批全目录评分，避免存储完整用户物品矩阵 | 是 |
| src/paths.py | 新增代码的资源根目录 | 是 |
| src/experiments/best.py | 本机历史固定配方及训练内划分准备 | 仅best |
| src/experiments/verification.py | 本机固定配方的训练及条件内部审计 | 仅best |
| src/data/splits.py | 从原train构造开发/内部审计 | 仅best |
| configs/server_nfgcl.json | 服务器固定配方 | 是 |
| configs/server_native128.json | 服务器引用的纯FMRec配置 | 是 |
| configs/best_window.json | 本机历史配方 | 仅best |
| configs/server_paper128.json | 原基线配置及基线回归检查 | 基线对照 |

8个受保护文件保持原位置与字节：src/main.py、server_train.py、model.py、fmrec.py、
full_sequence_data.py、utils.py、trainer.py、stable_optimizer.py。新增训练调用原FMRec模型、数据加载与训练，未复制改写基线。

固定主要参数为图分数0.05、图8类、窗口10、候选池100、窗口权重0.75、保留分数间隔、head0。
窗口仅使用预测前历史的交互顺序，不使用时间戳，不执行兴趣升降级。
关闭模块仍支持：--no_adapter、--graph_weight 0、--window_weight 0。

## 本次移出范围

旧生命周期模型、旧生命周期训练/推理入口、旧fusion桥接、5份生命周期配置、旧PowerShell脚本、旧生命周期说明、
4份专用测试，以及cropped.py内未使用的搜索调度已备份移出。
混合测试文件仅移出旧流程的测试，保留基线数值、数据覆盖、原测试隔离、断点恢复和当前方案回归检查。
实际清单与备份位置见[PROJECT_LAYOUT.md](PROJECT_LAYOUT.md)。

原数据、时间恢复文件、runs、旧检查点、解释器、Git历史均保留。
文件级清理没有删去当前模块内部可关闭的消融函数，避免破坏保留检查点和既有测试接口。

## 检查

```powershell
& .\.venv-server\Scripts\python.exe -B -m unittest discover -s tests -v
```

新增源码签名变化后请使用新输出目录，不能拿旧runs目录绕过恢复保护。
本机仅做CPU功能、微型训练参数与评分一致性检查，不声称4090全量结果。
