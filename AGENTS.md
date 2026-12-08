# 基线保护与新增模块约定

用户最新要求：基线代码不变，单独新增实验入口，只调整非基线代码。
以下8个文件必须在原位置保持原始字节；格式化、导入、资源路径和签名清单也不改：

- src/main.py
- src/server_train.py
- src/model.py
- src/fmrec.py
- src/full_sequence_data.py
- src/utils.py
- src/trainer.py
- src/stable_optimizer.py

新入口为src/experiments/main.py；不融合基线入口，不重建根目录实验main.py。
非基线模块为graph、adapter、fusion、interest、data、evaluation、experiments，
以及src/paths.py、src/__init__.py。旧生命周期及桥接已备份移出；基线main.py原样保留。

新增代码遵循PYTHON_STYLE.md及项目Black/isort/PyCodeStyle配置：
UTF-8、LF、4空格、79字符、导入分组、公共接口文档字符串。
禁止为了目录或风格修改而改变参数名、state_dict键、训练更新、损失或排序公式。
新增源码清单递归覆盖模块目录；源码签名变化使用新输出目录，不绕过恢复检查。

修改后运行CPU回归检查和对应小型功能检查；本机不做GPU排查。
服务器说明见SERVER_RUN.md。原数据、配置、检查点和旧实验不覆盖。
