# SHSE

**冻结分层世界模型中的短时域规划与长时域指导。**

[项目主页](https://suooous.github.io/SHSE/) · [v41论文](paper/SHSE_v41.pdf) · [英文完整指南](README.md) · [仿真视频](website/videos)

作者：Guojie Wang、Haitao Wang、Guowei Zou、Hejun Wu；中山大学。

SHSE只优化一个L2宏动作，并通过dense跨层投影保留L3目标评分。世界模型和L1执行器冻结，无需额外训练。SHSE-P保持原上层目标；SHSE-R在指导窗口中点刷新目标。

本发布版对应v41作者稿。公开算法使用独立Python包、语义配置和统一评测命令，不依赖内部实验编号。历史材料保留在[原始提交](https://github.com/suooous/SHSE/tree/e920ad4d5a8f751cf232b7942efb0256f29f8568)，来源映射见[迁移说明](docs/MIGRATION.md)。

## 安装和读取已有结果

使用Python 3.11：

```bash
git clone https://github.com/suooous/SHSE.git
cd SHSE
python -m pip install -e .
shse results
```

读取已有结果无需GPU。实际模型评测需要Linux、CUDA及评测依赖：

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e '.[eval,video]'
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

## 运行一个示例

```bash
shse assets fetch --environment fourroom --assets ./data
shse evaluate --environment fourroom --method shse_p \
  --checkpoint-seed 42 --tasks 0 --assets ./data \
  --output ./outputs/fourroom-smoke --max-steps 12 --record-video
```

下载工具核对模型、normalizer和任务SHA256。12步工程测试覆盖中点短L2求解，保存配置、轨迹、事件、视频和结果；`smoke_completed`不会进入正式成功率统计。输出目录不覆盖旧运行。`--max-seconds`限制每个任务的墙钟时间；输出根目录的`STOP`文件请求停止。

方法为`native`、`shse_p`、`shse_r`；环境为`antmaze`、`fourroom`、`pusht`。正式配置覆盖50任务，移除`--max-steps`后使用原350/210/90步预算。完整27组合命令可通过以下方式预览：

```bash
python scripts/reproduce.py --assets ./data --output ./outputs --dry-run
```

详见[安装](docs/INSTALL.md)、[完整复现](docs/REPRODUCING.md)、[协议](docs/PROTOCOL.md)。依赖声明不是历史完整锁文件；工程冒烟验收不等于重新验证全部论文结果。

## 已发布结果

| 方法 | Visual AntMaze | FourRoom | Push-T |
| :--- | ---: | ---: | ---: |
| Native H-JEPA L3 | 74.00 | 91.33 | 10.67 |
| SHSE-P | 78.67 | 95.33 | 11.33 |
| SHSE-R | 78.00 | 96.67 | 10.00 |

单位%，每格3个固定checkpoint×相同50任务。AntMaze区间跨零且任务面板参与开发；FourRoom未校正区间不跨零，但多重校正下界到零；Push-T未建立净收益。导航按50任务簇、Push-T按21来源episode簇解释统计，不把150个结果当独立任务样本。

## 视频与主页

两个AntMaze视频分别保留救回和丢失案例；使用既有逐步状态离线重渲染，不重新调用策略或推进物理仿真。播放时间按物理步对齐，不表示规划计算速度。代码和素材见[视频说明](docs/VIDEOS.md)。

```bash
shse video --trajectory examples/trajectories/antmaze_comparison.npz \
  --case rescue --output ./outputs/antmaze-rescue.mp4
python -m http.server 8000 --directory website
```

打开`http://localhost:8000`查看主页。部署和身份认证说明见[发布指南](docs/PUBLISHING.md)。

## 许可与引用

SHSE软件采用MIT许可；论文、第三方图像和第三方代码保留各自权利，见[LICENSE](LICENSE)。H-JEPA原许可单独保留。BibTeX和完整目录说明见[英文README](README.md)。
