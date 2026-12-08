# 非基线Python代码风格

按用户要求，以阿里云云效公开PyCodeStyle规则及本项目PEP8/PEP257约定执行。
UTF-8、LF、4空格、79字符行宽、每行一条语句、标准库/第三方/本地导入分组，
公共接口包含用途文档；不为格式改变数值逻辑、模型属性或检查点键。

检查范围：src下graph、adapter、fusion、interest、data、evaluation、experiments包，
以及paths.py、__init__.py和tests。
AGENTS.md列出的8个原基线文件必须跳过，不能为风格更改任何字节。

Black/isort配置在pyproject.toml；PyCodeStyle配置在setup.cfg。
可在独立开发环境安装requirements-style.txt，不改训练解释器。

```powershell
python -m black --check src/graph src/adapter src/fusion src/interest src/data src/evaluation src/experiments src/paths.py tests
python -m isort --check-only src/graph src/adapter src/fusion src/interest src/data src/evaluation src/experiments src/paths.py tests
python -m pycodestyle src/graph src/adapter src/fusion src/interest src/data src/evaluation src/experiments src/paths.py tests
```

格式化后必须重新核对8个基线文件哈希，运行CPU回归与必要参数/评分一致性检查。
