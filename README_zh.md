<div align="center">

# SHSE

### Short-Horizon Planning with Long-Horizon Guidance in Hierarchical World Models

**层次世界模型中由长程目标引导的短视野规划**

Guojie Wang · Haitao Wang · Guowei Zou · Hejun Wu<br>
中山大学，中国广州

[**论文 PDF**](paper/SHSE_v41.pdf) · [**English**](README.md) · [**环境配置**](docs/INSTALL.md) · [**代码与数据**](docs/CODE_AND_DATA.md) · [**引用**](#引用)

</div>

## 论文介绍

层次世界模型在不同时间尺度上规划。中间层预测的多步计划通常只执行第一段，随后便重新规划；尚未执行的预测续段仍会影响当前求解，但可能在下一次规划中被替换。

**SHSE（Short-Horizon Subgoal Execution，短视野子目标执行）**在推理阶段调整这一规划与执行接口：L2 只优化一个潜在宏动作，同时通过稠密跨层投影保留 L3 的长程终点指导。世界模型和 L1 执行器保持冻结，无需新增训练。

<p align="center">
  <img src="assets/framework.jpg" alt="SHSE 方法框架：短视野 L2 规划通过跨层投影保留 L3 目标指导，并与原生多步规划的续段替换进行比较。" width="100%">
</p>

- **长程指导：**L3 提供潜在子目标，短视野 L2 求解仍在 L3 空间评价预测终点。
- **短程求解：**一个 L2 宏动作覆盖 10 个物理步，由 L1 分两段缓存的五步动作执行。
- **目标更新独立设定：**持续目标版本 **SHSE-P**（历史标识 `FIXED`）在指导窗口内保留目标；刷新目标版本 **SHSE-R**（`N1`）在窗口中点更新目标。

完整目标函数、触发规则、状态恢复和目标更新安排见[方法与算法](paper/sections/03_method.tex)。仓库提供当前 **v41 作者稿**及其 LaTeX 源码。

## 主要结果

下表为配对评测中，相同本地三层 H-JEPA 基线下的成功率（%）：

| 方法 | Visual AntMaze | FourRoom | Push-T |
| :--- | ---: | ---: | ---: |
| 原生 H-JEPA L3 | 74.00 | 91.33 | 10.67 |
| SHSE-P（`FIXED`） | **78.67** | 95.33 | **11.33** |
| SHSE-R（`N1`） | 78.00 | **96.67** | 10.00 |

<p align="center">
  <img src="paper/figures/main_results_v21.png" alt="三个环境中的成功率及配对救回、损失数量。" width="100%">
</p>

每个单元格包含同一组 50 个任务在 42/43/44 三个固定检查点上的 **150 个检查点—任务结果**。AntMaze、FourRoom、Push-T 的预算分别为 350、210、90 个物理步，配对方法共享任务输入和求解器设置。

收益主要出现在导航任务。FourRoom 的未校正配对 95% 区间排除零，多重比较校正后的下界触及零；AntMaze 的配对区间包含零，而且该任务面板也用于方法开发；Push-T 尚未建立净收益。论文还报告接口对照、续段机制分析和单独的原生协议敏感性检查，详见[协议与数据覆盖](docs/CODE_AND_DATA.md)。

## 快速开始

### 检查资料和复核已保存结果

以下命令只需要 Python 标准库，不启动模型或模拟器：

```bash
git clone https://github.com/suooous/SHSE.git
cd SHSE
python verify_materials.py
python scripts/summarize_results.py
python reproducibility/v30_snapshot/verify_package.py
```

结果汇总脚本先核对来源哈希、检查点及任务身份，再重建上表并显示已保存的配对 95% 区间。它不会新增实验结果或重新运行 bootstrap。

### 配置评测依赖

历史 H-JEPA 代码要求 **Python 3.11、PyTorch 2.7.1**。与当前检查的 V100 参考环境对应的 Linux/CUDA 11.8 配置如下：

```bash
conda create -n shse python=3.11.13 -y
conda activate shse
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements/eval.txt
python scripts/check_environment.py
```

详细的无显示器渲染配置、源码导入、上游权重与任务数据下载、历史路径依赖见[安装说明](docs/INSTALL.md)。依赖清单根据源码声明整理，不能视为所有历史运行的精确环境锁文件。

**评测复现状态：**仓库包含历史实现与冻结配置；重新评测仍需准备权重、完整任务库、父实验回执并适配路径。目前尚未验证从干净克隆直接完成端到端评测。环境检查仅核对依赖元数据与模块可发现性。

### 编译论文

安装 [Tectonic](https://tectonic-typesetting.github.io/) 后：

```bash
make paper
# 所需 TeX 包已缓存时：
make paper-offline
```

输出为 `paper/build/main.pdf`，使用 v41 已保存的表格和图片。部分历史制表、绘图脚本依赖原工作区或旧版显示标签，使用前请阅读[论文与绘图工具说明](docs/INSTALL.md#paper-and-figures)。

## 仓库导航

| 内容 | 位置 |
| :--- | :--- |
| 当前论文、LaTeX 与表格 | [paper](paper) |
| 论文图片和可编辑素材 | [paper/figures](paper/figures) |
| 结果 CSV/JSON、统计快照与来源记录 | [paper/data](paper/data) |
| E040–E043、E045–E046、E049 实现与配置 | [v30_snapshot](reproducibility/v30_snapshot) |
| E044、E059 代码、配置与结果快照 | [reproducibility/runs](reproducibility/runs) |
| 环境配置与参考版本 | [docs/INSTALL.md](docs/INSTALL.md) |
| 核心实现入口与各实验数据对照 | [docs/CODE_AND_DATA.md](docs/CODE_AND_DATA.md) |
| 文件完整性校验 | [verify_materials.py](verify_materials.py) |

E049 已包含代码和配置，本次发布未包含其独立结果表。仓库保留部分案例可视化数组，未打包完整轨迹、全部原始日志和模型权重。

## 相关工作与致谢

本工作基于 **[H-JEPA](https://arxiv.org/abs/2610.06805)**。感谢上游作者公开[实现](https://github.com/kevinghst/H-JEPA)、[检查点](https://huggingface.co/jepa-world-models/h-jepa)与[评测数据](https://huggingface.co/datasets/jepa-world-models/h-jepa)。

相关背景包括 [LeWorldModel](https://arxiv.org/abs/2603.19312) 和 [Hierarchical Planning with Latent World Models](https://arxiv.org/abs/2604.03208)。[D²PPO](https://doi.org/10.1609/aaai.v40i22.38959)、[OGPO](https://arxiv.org/abs/2601.20701) 研究生成式策略，其策略生成步骤与 SHSE 的中间层潜在规划视野属于不同操作。完整引用见[参考文献](paper/sections/07_references.tex)，方法联系见[相关工作](paper/sections/02_related_work.tex)。

转载的 H-JEPA 代码保留其 [MIT 许可](third_party/H-JEPA-LICENSE)，LNCS 模板保留原有声明。本次发布未为论文及 SHSE 专有材料另行指定许可。

## 引用

如使用本工作，请引用作者稿。GitHub 也可通过 [CITATION.cff](CITATION.cff) 显示引用信息。

```bibtex
@misc{wang2026shse,
  title = {SHSE: Short-Horizon Planning with Long-Horizon Guidance in Hierarchical World Models},
  author = {Wang, Guojie and Wang, Haitao and Zou, Guowei and Wu, Hejun},
  year = {2026},
  howpublished = {Author manuscript},
  url = {https://github.com/suooous/SHSE}
}
```

资料问题可通过 [GitHub Issues](https://github.com/suooous/SHSE/issues) 反馈。通讯作者：Hejun Wu（[wuhejun@mail.sysu.edu.cn](mailto:wuhejun@mail.sysu.edu.cn)）。
