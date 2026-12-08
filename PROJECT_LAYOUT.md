# 当前交付结构

主要入口为 根目录main.py，固定配方在 configs/best_window.json。
调用链：main.prepare → verify_window_seed.execute →
server_train.train_one / server_nfgcl_fmrec.train_graph / train_adapter →
nfgcl_fmrec.calibrated_mix / window_probabilities / window_rerank。

原8个受保护基线、7份配置、所有原数据保留。
score_fusion.py和server_score_fusion.py是受保护main.py旧fusion分支的直接依赖，
保留以免旧入口失效；它们不会被新入口调用。
运行核心中旧算法开关保留兼容，默认固定入口不会启用失败扩展。

清理的开发搜索文件：tools/run_semantic_window.py、
tools/calibrate_window_weight.py、tests/test_head_guard.py、
tests/test_window_weight_calibration.py。其完整原文件与README在工程外zip备份。
保留的test_margin_window/test_nfgcl_window等仍检查重排和冻结行为。

本次备份：
D:\CodexWorkSpace\实验论文\BaseFMRec_best_release_20261208_144918

before_cleanup.zip为清理前源码和配置，archived保存移出文件；
protected_manifest.json和deployment.json记录逐文件保护校验与部署。
旧数据、runs、环境、IDE和Git未移走，不复制进源码备份。

原tools/run_best_window.py已合并到根目录main.py并归档移出，没有保留第二份启动实现。

服务器统一调用根main.py server；src/server_experiment.py提供全用户、CUDA、
分批全目录评估、多种子和恢复，细节见SERVER_RUN.md。
