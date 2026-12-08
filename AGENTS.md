# 新增 Python 代码约定

用户明确要求：只修改新增代码，不更改 FMRec 基线代码。

以下 `src` 文件及其内容受保护，格式化也不得修改：

- `main.py`
- `server_train.py`
- `model.py`
- `fmrec.py`
- `full_sequence_data.py`
- `utils.py`
- `trainer.py`
- `stable_optimizer.py`

新增代码遵循 `PYTHON_STYLE.md`。以阿里云云效公开的 PyCodeStyle 风格检测为依据，
使用 PEP 8 / PEP 257 与本项目配置：UTF-8、4 空格缩进、79 字符行宽、
每行一条语句、导入分组、清楚的命名及公共接口文档字符串。

Black 和 isort 配置位于 `pyproject.toml`，PyCodeStyle 配置位于 `setup.cfg`。
当前检查范围是两个新增 `src` 模块、`tools` 和 `tests` 中的新增 Python 文件。
添加新的实验模块时，应显式扩展检查范围，不能扩大到受保护的基线文件。

格式修改必须保留模型参数名、检查点字段、命令行接口及训练数值逻辑。
不要为风格重命名已有模型接口或改变训练配置。运行现有 CPU 回归测试核对功能。
本机 GPU 排查已由用户暂停；正式全量实验在 RTX 4090 服务器执行。

服务器新增模块src/server_experiment.py和根main.py纳入新增代码风格范围；
受保护的src/main.py及其余7个基线文件继续禁止修改。
