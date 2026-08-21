# AGENTS.md

## 项目概况

HuggingFace Transformers — 面向文本、视觉、音频、视频和多模态模型的预训练模型定义框架，支持推理与训练，是跨生态系统（PyTorch、vLLM、llama.cpp 等）的模型定义枢纽。

## 技术栈

- **语言**：Python 3.10+
- **核心框架**：PyTorch 2.5+
- **包管理**：pip + setuptools（`setup.py`）
- **代码检查**：ruff（lint + format）
- **类型检查**：ty（项目专用 type checker）
- **测试框架**：pytest + pytest-xdist（并行）+ pytest-random-order
- **依赖管理**：`src/transformers/dependency_versions_table.py`（由 `setup.py` 自动生成）
- **文档构建**：hf-doc-builder

## 关键命令

```bash
# 安装（editable 模式）
pip install -e ".[torch,testing]"     # 模型开发
pip install -e ".[quality]"           # 仅文档/小修复
pip install -e ".[dev]"               # 完整开发环境

# 代码质量检查
make style               # ruff 格式化 + lint 自动修复
make typing              # 类型检查 + 模型结构规则
make check-code-quality  # 完整代码质量检查
make fix-repo            # 自动修复所有可修复的仓库一致性问题

# 测试
make test                # 运行全部测试（并行）
pytest tests/models/bert/ -x -v    # 运行指定模型测试
```

## 目录结构要点

```
transformers/
├── src/transformers/            # 核心库源码（必须保留）
│   ├── models/                  # 504个模型实现（每个子目录含 modeling_*.py, configuration_*.py, tokenization_*.py）
│   ├── pipelines/               # Pipeline 推理 API
│   ├── generation/              # 文本生成策略
│   ├── training_args.py         # 训练参数定义
│   ├── trainer.py               # Trainer 训练循环
│   ├── modeling_utils.py        # PreTrainedModel 基类
│   ├── configuration_utils.py   # PretrainedConfig 基类
│   ├── tokenization_utils_base.py  # PreTrainedTokenizerBase 基类
│   ├── processing_utils.py      # Processor 基类
│   └── utils/                   # 内部工具函数
├── tests/                       # 测试套件
│   ├── models/                  # 各模型单元测试
│   ├── pipelines/               # Pipeline 测试
│   ├── trainer/                 # Trainer 测试
│   └── fixtures/                # 测试数据
├── docs/source/en/              # 英文文档
├── examples/                    # 训练示例脚本
├── setup.py                     # 包定义、依赖声明、extras
├── pyproject.toml               # ruff/pytest 配置
├── Makefile                     # 开发命令入口
└── conftest.py                  # pytest 全局配置
```

## 编码规范

### 代码风格
- 行宽限制：119 字符（pyproject.toml 中 `line-length = 119`）
- 使用双引号字符串（Black 风格）
- 缩进使用空格，不使用 tab
- import 顺序：isort 规范，`known-first-party = ["transformers"]`
- `__init__.py` 中忽略 `F401`（未使用导入）、`F403`（通配符导入）

### 模型实现规范
- 每个模型目录包含：`modeling_*.py`、`configuration_*.py`、`tokenization_*.py`（可选）
- 模型类必须继承 `PreTrainedModel` 或其子类
- 配置类必须继承 `PretrainedConfig`
- 使用 `@auto_docstring` 装饰器自动生成文档字符串
- 遵循 `docs/source/en/modeling_rules.md` 中的结构规则

### 类型注解
- 使用 `Optional`、`Union` 等类型标注
- 默认值为 `None` 时使用 `Optional[T]`（RUF013 规则检查）

## 禁止事项

- **不要** 在 `__init__.py` 中添加未使用的导入（CI 会检查）
- **不要** 修改 `src/transformers/dependency_versions_table.py`（由 `make fix-repo` 自动生成）
- **不要** 在模型文件中添加过度抽象（保持代码可读性和独立性）
- **不要** 提交测试脚本或无关文件到 PR
- **不要** 添加不必要的注释或"busywork"式修改
- **不要** 跳过 `make fix-repo` 直接提交代码
