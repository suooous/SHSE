# SHSE 独立发布版验收

本地实现与验收日期：2026-12-26。目标为已发布SHSE v41作者稿；后续ICME研究稿未混入。发布分支为`release/standalone-and-project-site`，原始提交`e920ad4d5a8f751cf232b7942efb0256f29f8568`通过`archive/v41-evidence`保留；另有仓库外完整历史归档。

## 已交付

- 独立可安装`shse`包，统一assets/evaluate/results/video命令；三环境九套语义配置，单份固定H-JEPA源码。
- 公开运行不读取任何Exxx目录、父实验receipt或baseline轨迹。模型与normalizer按固定上游版本获取；任务文件按历史SHA256核验；AntMaze初始化状态作为公开资源随包提供。
- 公共方法为native、SHSE-P、SHSE-R；目标时序、窗口资格、dense投影、缓存动作、原生优先和随机数/缓冲恢复保留。历史其他消融源码保存在固定历史提交，主结果CSV/机制面板等原始证据仍在paper/data。
- 新评测写配置、进度、轨迹、关键输入、规划事件、结果回执，可选记录实际观测视频；明确区分正式结果、短工程测试与渲染协议偏离。
- 两段AntMaze已有轨迹仿真视频：task8救回、task26丢失，各18.55秒。配套海报、可重渲染状态、场景和来源JSON。离线视频代码不调用策略或mj_step。
- 响应式项目主页，含方法图、可切换目标时序、两个对比视频、结果表、复现入口及引用；已配置CI和GitHub Pages工作流。

## 实际通过的验收

1. 26项自动测试通过：三方法对冻结历史实现的多窗口动作/状态一致性；成功/终末/短预算处理；旁路异常恢复与解除包装；资产损坏不覆盖旧文件；工程/渲染偏离结果排除等。见tests.xml。
2. 三环境真实模型checkpoint42/task0各12步，覆盖实际中点短L2求解；与历史前12步动作、策略输入哈希、flags逐项完全一致；AntMaze integration state也完全一致。见historical_prefixes.json及各smoke.json。只验收这些方法/任务/前缀，未声称重跑全部1350回合。
3. AntMaze初验定位Mesa与NVIDIA EGL差异：前10步状态/动作相同，后续像素最大差4级导致重规划分叉。冻结旧适配器在新运行层同样分叉，公开与旧适配器12步动作完全一致。显式使用匹配NVIDIA EGL后历史前12步完全一致；修复加入生产检查及安装文档。保留全部工程输出，累计6次12步、72控制步，环境初始化另计。
4. wheel安装到与源码无关的临时目录后，可执行结果查询、配置dry-run并从wheel加载唯一骨干模块和初始化资源。见wheel.json。
5. 主页重新设计后，浏览器检查覆盖320/390/768/1440四种宽度、四张论文图加载与放大、键盘切换、两段视频实际解码与播放、手机菜单和两种复制按钮；无JavaScript错误、资源404或横向页面溢出。见browser.json和更新后的桌面/首屏/手机截图。
6. 87个原论文/图表/结果资产与原始Git提交SHA256相同；已保存1350结果汇总和原统计快照核查通过。见original_artifacts.json。

## 外部状态与限制

GitHub公共读取可用，但当前环境无GH_TOKEN/GITHUB_TOKEN、gh登录或SSH密钥，发布检查明确失败。因此尚未推送、未启用Pages、未创建远程PR，远程Actions也未运行。`scripts/publish_github.py`已准备好认证检查、非强制推送、Pages配置和部署请求；本地成果、提交和归档可直接验收。

公开Hugging Face normalizer直连下载本轮超时，未把它记为下载成功；见public_download.json。下载器的SHA校验/原子替换和本地缓存导入已测试，真实模型/任务来自既有、哈希匹配的公开资产缓存。网络恢复或配置HF_ENDPOINT后可执行公开下载；不能将本地验收等同网络端到端下载已通过。

当前工程检查不构成完整论文结果的重新科学确认，也不声称跨驱动/设备的完整长轨迹位级一致。原科学结论、置信区间、正负例与证据边界保持不变。没有训练、算法调参、扩任务、自动重试或持续监控；源runs文件未改写。

## 本地验收入口

- 主页：website/index.html；可通过`python -m http.server 8765 --directory website`预览。
- 代码：src/shse；完整使用方法见README.md/README_zh.md。
- 视频：website/videos/antmaze-rescue.mp4、antmaze-loss.mp4。
- 二进制安装包：dist/shse-1.0.0-py3-none-any.whl。
- 仓库外SHSE_standalone_v1.zip及SHSE_standalone_v1.bundle提供最终源码/视频和Git历史交付。

## 主页视觉修订（2026-12-26）

依照用户反馈重做主页：正式论文标题与作者居中，白底配深绿/铜色，使用论文实际框架图、投影时序图、主结果图和执行诊断图。去除原产品落地页式标语；视频使用两个可直接切换的案例标签。四图均支持弹窗放大、滚动查看与下载；原图/显示副本SHA256见website/assets/figures/provenance.json。框架图提供响应式WebP副本，其他三图保留原SVG字节。此次仅修改展示与网页验收，不改算法、论文、原始图表、统计数据或实验协议。

## GitHub 首页修订（2026-12-26）

中英文 README 改用实际论文框架图，新增双案例视频封面与主结果图，将快速开始、复现、文档和引用做成明确入口。CUDA 安装与目录/证据校验说明折叠，详细工程流程保留在已有指南。未使用尚未运行的 CI 状态徽章；本次 GitHub 实时请求被网络拒绝，本地预览不代表已同步线上。未修改算法、实验或论文证据。发布脚本也已补齐 About 描述和研究 topics 的设置；需认证后才会实际写入，尚未作远程执行验收。
