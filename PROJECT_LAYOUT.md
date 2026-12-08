# 清理范围及恢复位置

当前新增实验入口为src/experiments/main.py，只保留best/server模式。原src/main.py及另外7个基线文件逐字节不变。
原基线入口的baseline模式继续可用；旧fusion生命周期模式已移出，原文件的帮助文本因基线保护没有修改。

清理前完整源码、测试、配置、根目录文档备份：
D:\CodexWorkSpace\实验论文\BaseFMRec_cleanup_20261208_170045\before_cleanup.zip

逐文件删除原因和SHA256：
D:\CodexWorkSpace\实验论文\BaseFMRec_cleanup_20261208_170045\removed_manifest.json

src/experiments/cropped.py中5个共用函数提取至training.py，函数AST保持一致；
图、适配器、融合、窗口模型与训练/排序公式未改变。旧搜索调度不再留在工程中。
实际服务器/本机依赖文件职责见README.md。

备份不含原始数据、runs和解释器，因为这些目录没有删除或移动。
恢复旧流程时请将备份解压到独立目录，不覆盖当前工程或原结果。
新旧源码签名不同；当前代码启动实验使用新输出目录。
