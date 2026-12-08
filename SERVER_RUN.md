# 服务器运行：FMRec / NFGCL / 图残差 / 窗口重排

唯一日常入口为`src/experiments/main.py`。服务器用 `src/experiments/main.py server ...`，
不加子命令仍运行本机128用户历史方案；基线入口src/main.py未修改。

## 获取本次交付代码

本次交付分支是Dev2_NFGCL，包含清理后的模块目录和完整服务器流程。
首次获取：

```powershell
git clone --branch Dev2_NFGCL --single-branch https://github.com/minhaoliu19/BaseFMRec.git BaseFMRecCode
Set-Location BaseFMRecCode
```

已有克隆且工作区无未提交改动时：

```powershell
git switch Dev2_NFGCL
git pull --ff-only origin Dev2_NFGCL
```

服务器使用src/experiments/main.py的server模式。
不加server会进入本机CPU裁剪复现；原src/main.py仅保留baseline用途，旧fusion生命周期已归档。
新入口不支持旧入口的--cuda_safe；不要将旧命令的参数直接复制到新入口。

## Windows + RTX 4090 环境

安装64位Python3.10及NVIDIA驱动，进入克隆后的工程目录。使用全新环境，
不要复制本机 `.venv-server` 到另一台机器。

```powershell
py -3.10 -m venv .venv-server
& .\.venv-server\Scripts\python.exe -m pip install --upgrade pip
& .\.venv-server\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
& .\.venv-server\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv-server\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

PyTorch安装命令依据官方历史版本页：
https://pytorch.org/get-started/previous-versions/#v251 。
对应CPU安装可将cu124换成cpu；项目本机仅执行CPU验证。
Linux也可用Python3.10创建venv后运行相同pip与新入口命令。

## 数据放置与核验

保持项目原数据不变，按以下目录将已有预处理文件同步到服务器：

```text
datasets/data/ml-100k/dataset.pkl
datasets/data/amazon_beauty/dataset.pkl
datasets/data/steam/dataset.pkl
datasets/data/yelp/dataset.pkl
```

需要dict字段train、val、test、smap，保持原编号和划分。
`datasets/server_dataset_manifest.json`提供本机四份源文件SHA256用于对照。
Git忽略规则不代表历史已跟踪的数据不在仓库中；克隆后先检查这些文件是否存在，
缺失时传输已有文件，不重新生成编号。新恢复的时间数据不参与当前模型。
Yelp真实物品0由受保护加载器在内存中加1，源文件不修改。

## 服务器首次执行顺序

完成环境安装后，先检查依赖，再跑当前服务器GPU上的微型完整流程：

```powershell
& .\.venv-server\Scripts\python.exe -m pip check
& .\.venv-server\Scripts\python.exe -B src/experiments/main.py server --device cuda --smoke --output runs/server_cuda_smoke_01
```

这一步才实际验证服务器上的CUDA算子、反向传播和三个训练阶段。
微型训练仅2epoch，不用命中率判断算法好坏。
成功后使用下方全量命令和另一个新目录；不要在smoke目录改配置恢复全量训练。

四份已处理dataset.pkl目前均属于仓库已跟踪文件，正常克隆应能取得；
如果传输或精简副本没有这些文件，请补齐已有原文件，不能自行重建划分。

## 默认正式训练协议

```powershell
& .\.venv-server\Scripts\python.exe -B src/experiments/main.py server --dataset ml-100k --device cuda --seeds 1997 1998 1999 --output runs/server_ml100k_01
```

默认所有用户、所有原训练交互、所有可训练前缀，无60分钟限制。
每个前缀最多输入FMRec最近50条历史，但历史较长用户的更早前缀也全部训练，
不是只截取每用户最后80条。NFGCL按二部图定义去重用户—物品对，
遍历全部唯一训练边；FMRec/适配器仍遍历全部交互前缀。推荐候选是完整原目录，不负采样评估。
ML-100K预期943用户、1682候选、97171训练前缀。

默认 `--protocol original_validation`：保留原train和val，所有模型使用同一train；
只用val选检查点及报告结果。原test虽然存在于源pickle结构中，绝不用于训练、
调参或评估。没有自动重测旧正式测试的开关，因此结果是验证结果，不是正式测试。
既有正式测试已被早期试验查看，本发布不声称提供新的独立测试收益。

Beauty、Steam、Yelp分别修改 `--dataset` 为 `amazon_beauty`、`steam`、`yelp`，
使用不同输出目录。服务器版不自动缩小这些数据或改变异常batch。
大数据耗时取决于CPU/内存/显卡；全图传播、全目录分类及排序可能耗时较长。

检查数据/协议，不启动模型训练：

```powershell
& .\.venv-server\Scripts\python.exe -B src/experiments/main.py server --dataset ml-100k --device cuda --output runs/check_ml100k --check_only
```

check_only验证数据与参数，不证明当前机器GPU可训练。
完成检查后若使用同一目录开始训练，增加 `--resume`；也可换新输出目录。

## 本机快速检查与训练内审计

```powershell
& .\.venv-server\Scripts\python.exe -B src/experiments/main.py server --device cpu --output runs/server_smoke --smoke
```

smoke默认8用户、最多20条原训练交互、16维、每阶段2epoch，强制使用
train_holdout协议；仅检查工程流程，不作为推荐效果证据。

如需训练内开发/审计：加 `--protocol train_holdout --audit_internal`。
它从每用户原train末尾留2条作开发和内部审计，不使用原val/test目标。
每个用户至少需4条保留交互，否则直接报错，不默默跳用户。
只在冻结候选开发NDCG20严格超过纯FMRec且HR20不下降后打开一次内部审计。
内部审计已使用的划分必须如实报告，不得据其继续选参数。

## 固定方法与消融

配置位于 `configs/server_nfgcl.json`，引用原样保留的server_native128.json。
FMRec原核心不改；先基线，再NFGCL，再冻结基线训练残差适配器。
默认图分数0.05，图8类，W10，Top100，原分数间隔，窗口0.75，head0。
这些是旧裁剪开发获得的配置，向全量数据迁移的收益尚未证明。

| 参数 | 用途 |
|---|---|
| --no_adapter | 去掉图残差，使用纯FMRec分数作为第一路 |
| --graph_weight 0 | 关闭直接图分数；图仍用于类别及单支对照 |
| --window_weight 0 | 关闭窗口重排 |
| 三项一起使用 | 最终排名严格退回纯FMRec；图单支仍训练以报告对照 |
| --batch_size 256 | 改FM训练batch；与配对基线一起改变并使用新目录 |
| --eval_batch_size 64 | 按用户分批全目录评分，避免存储全部用户分数 |
| --epochs / --graph_epochs / --adapter_epochs | 覆盖三个阶段最大epoch |
| --users 128 / --max_train 80 | 显式裁剪；0为全部，默认0 |

需要修改学习率、类别数和窗口时复制JSON配置再给 `--config`，新配置用新目录。
不根据旧测试或已打开审计选择参数。修改评估batch也可能改变生成随机流，
因此记录为协议变化，同一配对实验各模型始终使用同一个评估batch。

## 恢复、暂停与产物

同一命令增加 `--resume` 从完整epoch的latest恢复；源码、数据、设备、线程、
配置、种子或裁剪条件改变会拒绝恢复。跨CPU/GPU迁移不是精确恢复。
`--stop_after_epochs 1` 每次调用每阶段最多新增1个epoch，未完成阶段记录paused。
`--budget_minutes 60` 可选每种子调用时间上限，在epoch边界暂停；默认0不限时。
预算、暂停参数可在恢复时调整，其余实验配置必须一致。
首个epoch必须完整运行，时间上限不是强制杀进程的硬截止。

```text
runs/server_ml100k_01/
  server_protocol.json          数据/配置/源码签名与完整用户组
  environment.json             解释器、Torch、CUDA等环境
  summary.json                 多种子验证均值与是否全部完成
  seed_1997/
    baseline/{best,latest}.pt   纯FMRec检查点
    nfgcl/{best,latest}.pt      图模型检查点
    graph_fm/{best,latest}.pt   适配器检查点（启用时）
    */history.json             实际epoch、覆盖数与耗时
    frozen_selection.json      配方及验证选点在审计前冻结
    categories.pt              潜在类别、中心和训练先验
    validation.json            各模型六项验证指标与Top20进出
    validation_target_ranks.csv 每个真实目标在各分支中的排名
    result.json                该种子的结果、参数量和总耗时
```

全目录分数只保留当前用户batch，不落盘巨大的users×items矩阵；CSV仅存真实目标排名。
输出目录有跨进程锁，禁止两个训练同时写入相同实验。多种子顺序执行。
非有限数值立即报错，不跳过batch、不填充NaN；优先排查保存的failure及latest。

## 交付验证边界

本机只做CPU小型训练、分批评分一致性、全部前缀覆盖、暂停恢复参数一致性及回归检查。
没有执行本机GPU排查，也没有4090全量结果。图和适配器增加参数与计算，
result.json分别报告参数量、日志时间，不能当作等参数/等算力归因结论。

CUDA运行关闭TF32和AMP，环境记录是否启用确定性算法；本入口不强制所有CUDA算子确定性。
CPU连续/恢复参数一致性已经检查，CUDA位级一致性仍需在服务器实际核验。

## 本次发布已完成的检查（2026-12-08）

| 检查项 | 结果 |
|---|---|
| 原基线8文件 | 字节不变 |
| Python3.10.11 / Torch2.5.1+cu124 / NumPy1.24.4 / SciPy1.10.1 / timm0.6.13 | 本机导入正常，pip check通过 |
| CPU回归检查 | 64项通过 |
| 含空格的新目录、不同工作目录启动 | 通过 |
| CPU微型完整流程 | 5次完成，覆盖两种协议、多种子、16维和128维 |
| 命令行分阶段暂停/恢复 | 基线、图、适配器各阶段暂停后完成；与连续运行117个状态张量、指标及Top20进出一致 |
| 四数据集全量数据/参数预检查 | 全部通过；预检查不执行CUDA训练 |
| RTX4090 / CUDA完整epoch与显存 | 本机未执行，需在目标服务器验证 |

| 数据集 | 用户 | 全目录物品 | 训练前缀 |
|---|---:|---:|---:|
| ml-100k | 943 | 1682 | 97171 |
| amazon_beauty | 22363 | 12101 | 131413 |
| steam | 281428 | 13044 | 2644601 |
| yelp | 100567 | 59979 | 2504367 |

微型检查没有重评旧正式测试；也不能据此证明正式训练收敛或新方法稳定优于纯FMRec。
训练产物中的Frozen_window是最终窗口重排分支，Frozen_fusion是其重排前融合对照，
FMRec、NFGCL、GraphFMRec分别用于分析三个阶段的贡献。
