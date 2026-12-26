<div align="center">

# SHSE

### Short-Horizon Planning with Long-Horizon Guidance<br>in Hierarchical World Models

[Guojie Wang](https://scholar.google.com/citations?user=X5e0UiQAAAAJ) · Haitao Wang · Guowei Zou · Hejun Wu<br>
中山大学

[**论文**](paper/SHSE_v41.pdf) · [**项目主页**](https://suooous.github.io/SHSE/) · [**视频**](#仿真视频) · [**English**](README.md)

</div>

<p align="center">
  <a href="paper/SHSE_v41.pdf"><img src="assets/framework.jpg" width="100%" alt="论文中的 SHSE 框架：L2 优化一个宏动作，通过 dense 跨层投影保留 L3 目标评分，L1 执行器与世界模型保持冻结。"></a>
</p>

**短时域子目标执行（SHSE）**将中间层规划集中在下一段可执行动作，同时保留长时域潜在目标的指导。方法复用冻结的三层 H-JEPA 模型，无需额外训练。**SHSE-P** 保持上层目标，**SHSE-R** 在指导窗口中点刷新目标。

[快速开始](#快速开始) · [实验结果](#实验结果) · [完整复现](#完整复现) · [文档](#文档) · [引用与许可](#引用与许可)

## 仿真视频

<table>
  <tr><th width="50%">救回案例 · 任务 08</th><th width="50%">失败反例 · 任务 26</th></tr>
  <tr>
    <td><a href="website/videos/antmaze-rescue.mp4"><img src="website/videos/antmaze-rescue.jpg" alt="AntMaze 任务 8：Native 与 SHSE-P 的视频封面。"></a></td>
    <td><a href="website/videos/antmaze-loss.mp4"><img src="website/videos/antmaze-loss.jpg" alt="AntMaze 任务 26：Native 与 SHSE-P 的视频封面。"></a></td>
  </tr>
  <tr><td>Native：350 步失败<br>SHSE-P：222 步成功<br><a href="website/videos/antmaze-rescue.mp4">打开视频</a></td><td>Native：219 步成功<br>SHSE-P：350 步失败<br><a href="website/videos/antmaze-loss.mp4">打开视频</a></td></tr>
</table>

两例均为事后选择的定性案例，使用相同 checkpoint、按物理步对齐播放。视频从既有 MuJoCo 状态离线渲染，不重新调用策略或推进物理仿真；播放速度不表示规划计算速度。[来源与制作说明](docs/VIDEOS.md) · [主页播放器](https://suooous.github.io/SHSE/#demos)。

## 快速开始

使用 **Python 3.11**。读取已有结果无需 GPU，也不下载模型：

```bash
git clone https://github.com/suooous/SHSE.git
cd SHSE
python -m pip install -e .
shse results
```

<details>
<summary>评测环境安装与 12 步运行示例</summary>

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e '.[eval,video]'
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

shse assets fetch --environment fourroom --assets ./data
shse evaluate --environment fourroom --method shse_p \
  --checkpoint-seed 42 --tasks 0 --assets ./data \
  --output ./outputs/fourroom-smoke --max-steps 12 --record-video
```

实际模型评测需要 Linux、CUDA；AntMaze 还需要 NVIDIA EGL。下载工具核对模型、normalizer 和任务 SHA256。12 步工程测试覆盖中点短 L2 求解，保存配置、轨迹、事件、视频和结果回执；`smoke_completed` 不进入正式统计。输出目录不覆盖旧运行，`--max-seconds` 限制每个任务的墙钟时间，输出根目录的 `STOP` 文件请求停止。

依赖声明不是历史完整锁文件。驱动、缓存、下载端点和故障排查见[安装指南](docs/INSTALL.md)。

</details>

只检查配置、不开启模型或仿真：

```bash
shse evaluate --config configs/antmaze/shse_r.json \
  --tasks 0 --output ./outputs/preview --dry-run
```

## 实验结果

<p align="center"><img src="paper/figures/main_results_v21.png" width="100%" alt="论文主结果图：三个环境的成功率，以及两个目标策略对应的救回与丢失数量。"></p>

成功率（%），每格为 3 个固定 checkpoint × 相同 50 个任务：

| 方法 | Visual AntMaze | FourRoom | Push-T |
| :--- | ---: | ---: | ---: |
| Native H-JEPA L3 | 74.00 | 91.33 | 10.67 |
| SHSE-P | **78.67** | 95.33 | **11.33** |
| SHSE-R | 78.00 | **96.67** | 10.00 |

收益集中在导航任务。AntMaze 配对区间跨零，且任务面板参与过方法开发；FourRoom 未校正区间不跨零，但多重校正后的下界到零；Push-T 未建立净收益。

Checkpoint 为 42/43/44，物理步预算分别为 350/210/90。导航按 50 个任务簇、Push-T 按 21 个来源 episode 簇解释统计。[评测协议](docs/PROTOCOL.md) · [逐任务结果](results/main.csv)。

## 完整复现

方法名为 `native`、`shse_p`、`shse_r`，环境名为 `antmaze`、`fourroom`、`pusht`。规范命名的配置与有限启动器覆盖 3 环境 × 3 方法 × 3 checkpoint 的 27 条命令，每条运行 50 个任务。

```bash
# 只预览命令，不执行评测。
python scripts/reproduce.py --assets ./data --output ./outputs --dry-run

# 汇总已完成的正式任务。
shse results --directory ./outputs
```

资产获取、显式执行、预算与输出验收见[完整复现指南](docs/REPRODUCING.md)。安装与 CI 不触发完整矩阵。独立实现通过冻结历史适配器和三环境有限前缀对照进行工程验收；原论文结果保留，未声称重新运行全部 1,350 个结果。见[已执行验收及边界](validation/README.md)。

## 文档

| 文档 | 内容 |
| :--- | :--- |
| [安装](docs/INSTALL.md) | 依赖、CUDA/EGL、模型与资产校验 |
| [复现](docs/REPRODUCING.md) | 短测试、完整矩阵、结果回执与汇总 |
| [协议](docs/PROTOCOL.md) | 目标时序、预算、配对比较与统计边界 |
| [视频](docs/VIDEOS.md) | 既有轨迹、来源与重新渲染 |
| [迁移](docs/MIGRATION.md) | 历史行为、源码映射与兼容性 |
| [英文说明](README.md) | 完整目录、证据校验与 BibTeX |

运行入口位于 `src/shse/`，配置位于 `configs/`，不依赖内部实验编号或父运行回执。原始快照保留在[历史提交](https://github.com/suooous/SHSE/tree/e920ad4d5a8f751cf232b7942efb0256f29f8568)。本发布版对应 v41 作者稿。

本地预览项目主页：

```bash
python -m http.server 8000 --directory website
```

打开 `http://localhost:8000`。[部署说明](docs/PUBLISHING.md)。

## 引用与许可

BibTeX 见[英文引用入口](README.md#citation)，也可使用 GitHub 的 “Cite this repository”。SHSE 软件采用 [MIT 许可](LICENSE)，[H-JEPA 原许可](third_party/H-JEPA-LICENSE) 单独保留；论文与第三方图像保留各自权利。感谢 H-JEPA 作者提供模型、代码与任务。

问题反馈：[GitHub Issues](https://github.com/suooous/SHSE/issues)；联系作者：[Hejun Wu](mailto:wuhejun@mail.sysu.edu.cn)。
