# PyTorch Learning - 常用命令
# 用法: make help

VENV    := .venv
PY      := $(VENV)/bin/python
JUPYTER := $(VENV)/bin/jupyter
UV      := uv
KERNEL  := pytorch-learning
NB_DIR  := notebooks

.DEFAULT_GOAL := help
.PHONY: help setup install unhide kernel check lab notebook test clean freeze

help: ## 显示所有可用命令
	@grep -E '^[a-zA-Z_-]+:.*## .*' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: install kernel ## 完整初始化: 安装依赖 + 注册 Jupyter 内核
	@echo "==> 环境就绪, 运行 'make lab' 启动 JupyterLab"

install: unhide ## 安装依赖 (requirements.txt + 本地包可编辑安装)
	$(UV) pip install --python $(PY) -r requirements.txt
	$(UV) pip install --python $(PY) -e .

unhide: ## 清除 .venv 上的 hidden 标记 (IDE 创建的虚拟环境带此标记, site.py 会跳过 .pth, 可编辑安装会静默失效)
	@command -v chflags >/dev/null 2>&1 && chflags -R nohidden $(VENV) 2>/dev/null || true

kernel: ## 注册 Jupyter 内核 (pytorch-learning)
	$(PY) -m ipykernel install --user --name $(KERNEL) --display-name "$(KERNEL)"

check: ## 体检: 检查 torch / 设备 / 后端是否正常
	$(PY) scripts/check_env.py

lab: ## 启动 JupyterLab (推荐)
	$(JUPYTER) lab

notebook: ## 启动经典 Jupyter Notebook
	$(JUPYTER) notebook

test: ## 无头执行全部 notebook, 校验代码可运行
	@for f in $(NB_DIR)/*.ipynb; do \
		echo "==> executing $$f"; \
		$(JUPYTER) nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 "$$f" || exit 1; \
	done
	@echo "==> all notebooks executed successfully"

freeze: ## 重新生成完整依赖快照 requirements.lock.txt (保留精简的 requirements.txt)
	$(UV) pip freeze --python $(PY) > requirements.lock.txt
	@echo "==> requirements.lock.txt updated"

clean: ## 清理缓存与构建产物
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist
	rm -rf src/*.egg-info
	@echo "==> cleaned"
