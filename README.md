# pytorch-learning

一个面向 PyTorch 初学者的动手学习仓库：核心是 `notebooks/` 下按编号递进的教学笔记本，配套可复用的工具包 `pytorch_learning` 与一键式环境自检脚本。

## 项目简介

本仓库用于系统地学习 PyTorch，从环境自检、张量运算一路走到可训练的卷积神经网络：

- **notebooks/** —— 递进式教学笔记本（`00` ~ `09`），每个都配可运行的代码与中文讲解；
- **main.py** —— 不开浏览器也能跑的端到端演示脚本，串起设备选择、造数据、建模、训练、出结果；
- **src/pytorch_learning/** —— 可复用的 Python 工具包，统一设备选择、随机种子、模型与张量的可读摘要；
- **scripts/** —— 环境自检脚本，一条命令确认解释器、依赖与硬件加速是否就绪；
- **data/** —— 下载或生成的数据集存放目录（默认不纳入版本控制）。

依赖清单由 `requirements.txt` 管理，常用命令由 `Makefile` 封装。

> 全部笔记本都**自带合成数据、不依赖网络下载**，因此离线也能完整跑通；仓库内所有代码均已用
> `make test` 无头执行验证通过。

## 环境要求

| 项目 | 要求 |
| --- | --- |
| 操作系统 | macOS（arm64 / Apple Silicon） |
| Python | 3.10 及以上（推荐 3.12） |
| 硬件加速 | Apple MPS（PyTorch 官方发行版自带，无需额外配置） |
| 昇腾 NPU | 可选，需额外安装 `torch-npu`（版本号必须与 torch 一一对应，且仅提供 Linux wheel） |
| 包管理 | [uv](https://docs.astral.sh/uv/)（或任意兼容 PEP 517 的工具） |

> CUDA 不适用于 macOS；本仓库默认走 MPS 加速，无法使用时自动回退到 CPU。
> `select_device()` 与 `pytorch_learning.get_device()` 同时支持昇腾 NPU：
> 装了 `torch_npu` 且设备可见时会自动选中 NPU，未安装则静默跳过，不影响其它后端。

## 快速开始

### 1. 创建虚拟环境

```bash
uv venv --python 3.12
```

### 2. 安装依赖

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

### 3. 以可编辑模式安装本仓库的包

```bash
uv pip install --python .venv/bin/python -e .
```

安装后，在任意目录下都能 `import pytorch_learning`。

### 4. 注册 Jupyter 内核

```bash
.venv/bin/python -m ipykernel install --user --name pytorch-learning --display-name "pytorch-learning"
```

### 5. 启动 Jupyter Lab

```bash
.venv/bin/jupyter lab
```

在 Launcher 中选择 `pytorch-learning` 内核即可开始学习。

> 以上每一步都有对应的 `make` 封装，直接 `make setup && make lab` 即可完成初始化并启动。
> 若习惯激活虚拟环境，也可以先 `source .venv/bin/activate`，之后 `python` / `jupyter` 即指向本环境。

## 目录结构

```text
pytorch-learning/
├── notebooks/          # 教学笔记本，00 ~ 06 递进
│   ├── 00_setup_and_env_check.ipynb
│   ├── 01_tensor_basics.ipynb
│   ├── 02_autograd_and_gradients.ipynb
│   ├── 03_neural_network_from_scratch.ipynb
│   ├── 04_training_loop_mnist.ipynb
│   ├── 05_cnn_basics.ipynb
│   ├── 06_kda_recurrent_and_chunk_fwd.ipynb
│   ├── 07_kv_cache_c8_quantization.ipynb
│   ├── 08_parallelism_tp_pp_cp_sp_dp.ipynb
│   └── 09_ascendc_simd_vs_simt.ipynb
├── src/
│   └── pytorch_learning/
│       ├── __init__.py  # 公开 API 与 __version__
│       └── utils.py     # 设备选择、随机种子、张量/模型摘要
├── scripts/
│   └── check_env.py     # 环境自检（python scripts/check_env.py）
├── data/                # 数据集存放目录
├── outputs/             # 运行时产物（loss_curve.png 等，默认不入库）
├── main.py              # 端到端演示脚本（python main.py）
├── requirements.txt     # 依赖清单
├── pyproject.toml       # 包元数据与构建配置
├── Makefile             # 常用命令入口
└── README.md
```

## 常用命令

以下命令由 `Makefile` 提供，等价的手工命令写在括号内：

```bash
make setup   # 完整初始化：安装依赖 + 可编辑安装本仓库包 + 注册 Jupyter 内核
make lab     # 启动 Jupyter Lab（jupyter lab）
make notebook# 启动经典 Jupyter Notebook
make check   # 运行环境自检（python scripts/check_env.py）
make test    # 无头执行 notebooks/ 下的全部笔记本，校验代码可运行
make freeze  # 重新生成 requirements.lock.txt（全部传递依赖的精确版本快照）
make clean   # 清理缓存与构建产物
```

> `requirements.txt` 是**精简的直接依赖**清单（便于阅读和按需增删）；
> `requirements.lock.txt` 是**全量传递依赖**的精确版本快照（用于复现同一个环境）。
> 需要完全复刻环境时用：`uv pip install --python .venv/bin/python -r requirements.lock.txt`。

单独查看环境报告：

```bash
python scripts/check_env.py          # 完整报告
python scripts/check_env.py --quiet  # 只输出一行 PASS/FAIL
```

## 学习路线建议

按 `00` ~ `05` 的顺序推进，每个笔记本都以上一个的结论为前提：

1. **`00_setup_and_env_check.ipynb` —— 环境与自检**：torch 版本、`torch.backends.mps.is_available()`、CPU/MPS/CUDA 的区别与选择策略、随机种子与可复现性、张量健全性自检。
2. **`01_tensor_basics.ipynb` —— 张量基础**：张量的 shape/dtype/device、广播、索引与切片、形状变换（`view` / `reshape` / `transpose` / `permute`）、原地 vs 非原地操作、`cat` / `stack`、比较与布尔掩码、`torch.where`。
3. **`02_autograd_and_gradients.ipynb` —— 自动求导**：`requires_grad` 与计算图、`backward()` 与 `.grad`、梯度累加陷阱与清零、`torch.autograd.grad`、`gradcheck` 数值验证、`no_grad` 与 `detach`、非连续张量上 `view` 报错的原因。
4. **`03_neural_network_from_scratch.ipynb` —— 手写 MLP 与 `nn.Module`**：先用 `nn.Parameter` + 手写 SGD 从零实现一个 MLP，再用 `nn.Sequential` + `optimizer` 重写同一个模型并对比结果；`MSELoss` vs `CrossEntropyLoss` 的适用场景与「不要重复 softmax」的坑；参数量统计。
5. **`04_training_loop_mnist.ipynb` —— 完整训练循环**：`TensorDataset` + `DataLoader` 与 batch size 的影响、`train()` / `eval()` 模式、`torch.inference_mode()` 推理、逐 epoch 日志、损失曲线可视化、验证集准确率报告。
6. **`05_cnn_basics.ipynb` —— 卷积神经网络**：合成图像数据集、卷积输出形状的完整推导、卷积核与特征图可视化、池化与感受野、`BatchNorm2d` / `Dropout`、搭建并训练一个小 CNN、过拟合现象与缓解手段、迁移学习思路。

另有四个**专题笔记本**，可独立阅读，不依赖前 6 节：

7. **`06_kda_recurrent_and_chunk_fwd.ipynb` —— KDA 算子解析**：`recurrent_kda`（逐 token 递推，用于 decode / MTP）与 `chunk_kda_fwd`（分块并行，用于 prefill）两个算子的数学推导；delta rule 与通道级衰减门；输入契约（`q/k/v/g/beta/state`、GVA、开关语义）；两份纯 PyTorch 参考实现与「分块 == 逐 token」的数值交叉验证（误差 1e-16）；指数因子化溢出与 `(I+N)^{-1}` 病态两个数值陷阱；公式到真实 Ascend C 算子（Prepare / FwdH / Finalize 三段流水）的映射。

8. **`07_kv_cache_c8_quantization.ipynb` —— KV Cache 的 C8 量化**：C8（静态逐通道 INT8 KV cache）的仿射量化公式与对称/非对称模式；per-tensor / per-token / per-channel 三种粒度的误差对比（含离群通道实验）；完整链路「标定 scale -> 量化 -> 写入分页 cache -> 反量化 -> attention 输出误差」；显存收益算账与 7 个常见坑。

9. **`08_parallelism_tp_pp_cp_sp_dp.ipynb` —— 五种并行技术**：从昇腾 AICore 算子开发视角对比 TP / PP / CP / SP / DP 的切分维度、通信方式、目标与 KV cache 归属；用纯 PyTorch 模拟多卡执行并逐一验证与串行结果一致；CP 演示 Ring 交换 KV 块与按全局 chunk 下标归位，并接上 C8 量化分片；小结与 5 道练习。

10. **`09_ascendc_simd_vs_simt.ipynb` —— Ascend C 的 SIMD 与 SIMT**：执行模型/API/切分三张对照表；真实 Ascend C 代码骨架（UB tile + DataCopyPad vs `__simt_vf__` + VF_CALL + grid-stride）；4 个可运行演示覆盖索引映射、逐元素加、分支与散写竞争；选型速查与常见坑。

每个笔记本都自带可运行的合成数据与「小结 / 练习」，不依赖任何网络下载。`src/pytorch_learning/utils.py`
提供的是给**你自己的项目代码**用的工具包（设备选择、随机种子、张量/模型摘要），笔记本为了保持自包含
没有 import 它——想看用法请看 `scripts/check_env.py` 与 `main.py`。

### 不开浏览器也能跑：命令行演示脚本

`main.py` 把上述知识点串成一条完整链路（选设备 → 造数据 → 建模 → 训练 → 出结果 → 画损失曲线），
适合用来快速验证环境是否正常：

```bash
python main.py                    # 默认 200 轮，训练完打印总结并画出损失曲线
python main.py --epochs 20 --no-plot --quiet
python main.py --device cpu       # 显式指定设备
```

## 常见问题

### 提示 MPS 不可用（`MPS is not available` / `torch.backends.mps.is_available()` 返回 False）

- 确认是 Apple Silicon（arm64）机器：`uname -m` 应输出 `arm64`；
- 确认 Python 与 torch 架构一致（不要混用 x86_64 与 arm64 的解释器）：`python -c "import platform; print(platform.machine())"`；
- 确认 torch 版本足够新（`torch>=1.12` 才有 MPS），必要时在 `requirements.txt` 中升级后重新 `make setup`；
- 若实在无法使用 MPS，代码会自动回退到 CPU，训练会变慢但结果依然正确。

### 运行 notebook 报 `NameError: name 'torch' is not defined`（或某个函数名）

这不是代码 bug，而是**执行顺序**问题：每个笔记本的 `import torch` 等导入只写在**第一个代码格**
（标着「▶ 环境准备」）里，后面的格子都建立在它和前面几格之上。内核刚启动（或刚重开笔记本）
就单独点了中间某一格，前置格子没执行，报错就会长这样。

- **一次跑完整本**：菜单 **Kernel → Restart Kernel and Run All Cells**（JupyterLab）或工具栏 **Run All**；
  跑完之后再单独重跑任意一格都不会报错；
- **只补跑依赖**：报错信息里的名字定义在哪个格子，就先把那个格子（以及它上面的格子）跑一遍；
- **命令行校验**：`make test` 会无头执行 `notebooks/` 下全部笔记本，代码有语法/运行错误会直接失败退出。

判断依据：报错里的 `Cell In[1]` 表示出错的那格是**本内核里执行的第 1 格**——说明前面所有格子都没跑过。

### Jupyter 内核显示的解释器不对

内核是注册时绑定的解释器，重新注册即可：

```bash
python -m ipykernel install --user --name pytorch-learning --display-name "pytorch-learning" --force
```

也可以在 Launcher 里直接选择现有的 `Python 3 (ipykernel)`，但需要先执行 `make setup` 保证包已安装。

### `ModuleNotFoundError: No module named 'pytorch_learning'`（可编辑安装看似成功却不生效）

macOS 上如果 `.venv` 目录被标记为 hidden（PyCharm 等 IDE 创建虚拟环境时会给它加
`UF_HIDDEN` 标记），之后在该目录里新建的 `.pth` 文件会**继承**这个标记。
而 Python 的 `site.py` 会**跳过隐藏的 `.pth` 文件**——于是 `pip install -e .` 报成功，
路径却没进 `sys.path`，`import pytorch_learning` 依然失败。

```bash
chflags -R nohidden .venv      # 清除标记
```

仓库的 `make install` 已把这一步做成 `unhide` 目标并自动执行，无需手动处理。

### 如何安装新的包

- 优先写进 `requirements.txt`，再执行 `make setup`，环境与清单保持一致；
- 临时试用可以用 `uv pip install <包名>` 直接装进当前虚拟环境；
- 装完后运行 `make check` 确认环境依然正常。
