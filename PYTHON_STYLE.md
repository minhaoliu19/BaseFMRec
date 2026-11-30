# 新增代码的 Python 编码风格

本次按用户要求，只整理非基线 Python 代码，2026-11-30 完成。

## 规范依据

[阿里云云效官方说明](https://help.aliyun.com/zh/yunxiao/user-guide/supported-detection-rules)
明确其 Python 编码风格检测基于 PyCodeStyle。本项目据此采用
[PEP 8](https://peps.python.org/pep-0008/) 的排版与命名约定，并参考
[PEP 257](https://peps.python.org/pep-0257/) 编写文档字符串。

本文记录本工程实际执行的规则，不把社区转载文章或 Java 开发规约当作
阿里巴巴完整、统一的 Python 官方开发手册。

## 执行规则

1. 使用 UTF-8、LF 换行和 4 个空格缩进，不使用 Tab 缩进。
2. 代码行长度最多 79 个字符；通过括号和相邻字符串换行，保持字符串原值。
3. 每行一条语句，拆开分号连接、单行条件分支和单行循环。
4. 统一逗号、冒号、赋值、比较和算术运算符周围的空格。
5. 模块级函数、类之间留两行；方法之间留一行。
6. 导入按标准库、第三方库、本地模块分组，各组内部排序。
7. 函数、方法和普通变量使用 `snake_case`，类使用 `CapWords`，常量使用大写。
   保留已有公开接口、模型属性、配置键、检查点键，以及 PyTorch 的 `F` 别名、
   数学局部符号和 unittest 的 `setUp` 等约定名称，避免兼容性变化。
8. 新增核心模块和工具的公共类、函数及方法用三引号文档字符串说明用途。
9. 不为了格式而改变计算公式、浮点运算顺序、梯度路径、默认值或评估协议。

Black 统一采用双引号、括号换行和尾逗号；isort 使用兼容 Black 的导入格式。
PyCodeStyle 显式排除 `E203`、`W503`、`W504`：分别处理切片空格兼容问题和
运算符前后两种互斥的换行检查。未全局忽略超长行检查 `E501`。
独立工具和测试须先设置 `sys.path` 才能导入工程模块，这些必需的延迟导入
逐处标注 `# noqa: E402`；两个新增核心模块的模块级导入已集中到文件顶部。

## 修改范围与基线保护

本次格式化 12 个 Python 文件：

- `src/score_fusion.py`、`src/server_score_fusion.py`。
- `tools/predict_score_fusion.py`、`tools/inspect_adaptive_lifecycle.py`。
- `tests` 目录已有的 8 个 `test_*.py` 文件。

六个过长的测试方法名缩短为描述性名称，测试数量和断言保持不变，
原名与新名映射保存在 `PYTHON_STYLE_AUDIT.json`。模型公开接口名称保持不变。

八个受保护的基线及依赖文件是 `main.py`、`server_train.py`、`model.py`、
`fmrec.py`、`full_sequence_data.py`、`utils.py`、`trainer.py`、
`stable_optimizer.py`，全部逐字节不变。训练配置、数据及已有实验输出未修改。

`pyproject.toml` 和 `setup.cfg` 已限定当前检查范围，并排除受保护的基线文件。
未来新增模块时应显式将其加入范围。`AGENTS.md` 保存同样的维护约束。

## 后续检查与格式化

风格工具是可选开发依赖，版本保存在 `requirements-style.txt`。
如需安装，使用独立开发环境，避免改变训练解释器中的依赖：

```powershell
Set-Location 'D:\CodexWorkSpace\BaseFMRec\BaseFMRecCode'
py -3.10 -m venv .venv-style
& .\.venv-style\Scripts\python.exe -m pip install -r requirements-style.txt
```

只检查，不修改：

```powershell
& .\.venv-style\Scripts\python.exe -m black --check .
& .\.venv-style\Scripts\python.exe -m isort --check-only .
& .\.venv-style\Scripts\python.exe -m pycodestyle .
```

执行格式化后再检查：

```powershell
& .\.venv-style\Scripts\python.exe -m isort .
& .\.venv-style\Scripts\python.exe -m black .
& .\.venv-style\Scripts\python.exe -m pycodestyle .
```

## 本次验证与实验影响

- 12 个新增 Python 文件通过 Black、isort 和 PyCodeStyle 检查。
- 工程全部 20 个 Python 文件通过语法检查；现有 60 项 CPU 回归测试通过。
- 忽略导入分组、文档字符串和六个测试方法名调整后，可执行语法树一致；
  导入的符号集合相同，基线 8 个文件和全部 7 份训练配置的哈希一致。
- 固定随机种子前后对照中，损失、梯度、参数更新、优化器状态、状态机轨迹、
  融合分数和验证指标完全相同；Torch Adam 与 CPUAdam 的小型两阶段流程均一致。
- 旧检查点严格加载及预测结果一致，五个命令行入口帮助检查通过。
- 仅做 CPU 功能核验，没有进行本机 GPU 排查或服务器全量效果实验。

统一入口仍为 `src/main.py`。格式变动会改变融合实验的源码签名，
启动新的融合训练应使用新的 `--output` 目录，不覆盖旧实验或绕过签名检查。
纯基线的受保护源码保持不变。

备份：`D:\CodexWorkSpace\实验论文\BaseFMRec_before_python_style_20261130.zip`。
核验记录：`D:\CodexWorkSpace\实验论文\python_style_20261130`。
