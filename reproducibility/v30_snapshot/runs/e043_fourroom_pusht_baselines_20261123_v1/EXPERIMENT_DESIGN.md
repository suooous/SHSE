# E043｜FourRoom / Push-T 相关 H-JEPA 基线复现 v1.4

2026-11-23（北京时间）。L2，公开冻结模型的评价复现，不重新训练。先完成相关原生基线、工程与科学复核，再进入 SHSE；本包不自动启动 SHSE。

## 先尝试取消

查阅两规范、研究状态/决策、详细/精简记录、README §3、官方 eval_depth.sh、三个评价配置、本地论文 main_release.tex。E000a/b RESULTS.md 和模型目录仅覆盖 AntMaze；限定本机资产/结果检索未发现 FourRoom/Push-T 完成记录。已有任务文件不能提供新环境本地执行基线，因此本包不能用历史 AntMaze 结果替代。限定只复现后续 SHSE 所需 H-JEPA，而非整篇论文所有方法。

## 设计卡

- 核心问题/假设：公开冻结 H-JEPA 模型在官方任务/预算与当前平台的执行是否可信，形成后续 SHSE 的本地基线；不以成功率必须等于论文作为工程通过门。
- 最强竞争解释：配置、normalizer、任务恢复、Pymunk/渲染/版本、分块 RNG 与硬件数值差异导致复现偏差，或真实模型差异；不能将偏差先归因算法。FourRoom 存在饱和可能，Push-T L3本来较弱。
- 历史依据：E042已收口，多环境优先；E000a/b只AntMaze。论文 Fig.6 对应宏 DistrDLThreeHier=96.0±1.1%、PushtDLThreeHier=17.3±3.5%、PushtDLTwoHier=45.3±1.3%，论文数字仅外部参考，不能替代本地配对结果。
- 首要新增证据：FourRoom hjepa_l3/l3、Push-T hjepa_l3/l3、Push-T hjepa_l2/l2，三种子42/43/44，每组官方50任务。共450正式回合、9个模型组。模型/任务都不按成绩筛选；L2是独立强基线，不是L3模型的改层规划。
- 固定条件/识别范围：使用各自官方配置、公开对象checkpoint及随附normalizer；FourRoom210步/224像素、候选50/200/200；Push-T L3 90步/224像素、25/50/200；Push-T L2 90步、50/400。AdamW、lr、动作代价0/0.2、早停min30/patience5/delta0.01、最大90迭代均沿实际代码。禁扫参、禁训练、禁延长任务。
- RNG：沿官方当前默认 chunk_size=1；第task t的求解器seed=model_seed+t。CPU核对发现两个官方任务均缺seed列，原reset(seed=None)含OS熵。保持原文件只读，生成仅增加seed列的overlay：FourRoom按task_info.tasks[t].seed，Push-T按42+t；跨模型/后续方法同task固定相同环境seed。沿官方状态/goal/干扰物callables，未恢复来源轨迹隐藏动力学相位；全局Python/NumPy/Torch每个模型进程以model_seed固定。使用原生evaluate_from_dataset和World步进，不移植AntMaze的xy_neutral。工程记录日志开关的完整轨迹同一性。逐任务种子规则和环境seed补充如实报告；论文原始批量口径未知，不能声称逐轨迹精确复现论文。
- 统计单位：FourRoom为50独立生成task；Push-T的50窗口来自21条源episode，按源episode聚类并保留窗口/模型嵌套；150执行不是150独立任务。主要终点各模型与总体成功数/率；报告模型均值±SE（n=3）、FourRoom task/Push-T源episode聚类95%描述性区间。不检验相对论文的显著差异，不把外部论文结果做配对比较。当前无SHSE效应/最小增益门；后续比较须另冻结。
- 样本/精度：沿全部50官方任务；FourRoom任务聚类最坏95%正态半宽约13.9pp；Push-T源episode不均衡21簇需按实际窗口权重bootstrap，不预造精度，仅说明本地基线及较大偏差，不能排除小差异，bootstrap区间另算。无追加seed/task追求吻合。
- 隔离：无训练/开发/参数选择；工程用task0但不计正式结果，正式仍包含全部官方task0—49。此为公开benchmark复现，不宣称新任务独立确认。特权物理状态仅诊断。
- 公平预算：每组沿各自原论文配置，不声称L2/L3同算力；记录实际调用、迭代、耗时，日志时间非部署加速证据。
- 资产：HF jepa-world-models/h-jepa，冻结revision 08fc8a21208671a87741f2960aeba9b5db4420e0，仅9个相关对象及normalizer约0.97GB，放新runs资产目录，不改legacy。官方任务SHA见原SHA256SUMS，复制后核验。代码、配置、依赖与模型/normalizer逐文件SHA存manifest；权重下载校验LFS SHA，普通文件校验Git blob id。
- 工程预算：最多3000物理步（含失败/STOP验证），正式58500步，总61500。工程3种配置seed42各task0完整两遍（日志开/关；结束不混入正式），另3种子全部加载验证。STOP门单独≤10步。日志开关两遍各新进程、同task/seed/物理GPU；完整逐步原始输入（含pixels）SHA、实际动作/物理状态/flags必须一致（合法inactive distractor NaN按掩码/equal_nan处理），候选代价/输出/active状态有限，官方任务/目标一致，模型层级/normalizer齐备；日志必需字段齐全。不能只按成功/失败相同宣称轨迹一致。
- 资源：本机n16双V100S 32GB，正式最多8worker/每卡4；原工程每卡1、初始正式每卡2的通过记录保留。本次按用户明确要求调整调度并发，不自动扩大8。含工程24h（工程≤2h，从第一次GPU工程开始计），下载不计仿真预算但总下载限2GiB、网络失败最多3次/文件，不从头反复重下有效资产。单worker≤4h，最后一次有效事件1800秒无进展停止。产物≤64GiB，磁盘保留≥128GiB。若工程耗时不支持正式封顶则停止并报告，不私增墙钟。
- 记录：引用docs/RSI_EXPERIMENT_RECORDING.md。逐任务初态/RNG/原始任务SHA、实际动作/终止/物理诊断状态，每重规划输入/目标/候选初末/各轮cost与0/1/5/10/20/40/末快照、输出与求解records、代码版本。日志不参与决策。普通基线不额外执行未选候选反事实，不强行作成败因果归因。
- 停止：run根STOP，管理器/worker响应，原子保存部分证据/退出原因；任一工程必需门失败不派发正式，正式错误停止新派发、保留已完成。无自动实验重试/恢复、无自动SHSE/下一阶段；下载传输重试不属于重新仿真。
- 条件决策：工程可信且本地结果可解释→接受本地基线用于下一步冻结SHSE；工程失败→停止修实现，不把工程失败计模型失败；工程通过但与论文差异大→保留完整结果，优先配置/版本/批量RNG审计，暂缓SHSE收益声明，不追数值调参或扩大样本。相近结果也不证明SHSE有效。
- 推翻条件：发现可兼容的已有两个环境完成数据则复用/取消重复；发现资产不匹配或工程日志改变轨迹则拒绝正式；发现论文/当前脚本口径差异则披露并重新界定复现声明。
- 不能声明：重新训练复现、整篇论文全部对照复现、跨硬件逐轨迹一致、SHSE收益、递归学习、部署加速。
- 用户授权：本轮“先复现一下论文结果”，并明确选择“先复现相关 H-JEPA 基线（推荐）”，覆盖本包相关模型下载、实现、有限工程和正式评价；无需重复确认。后续SHSE等待基线复核。

## 五项准入与三阶段

研究价值：通过，补缺失环境本地基线。因果识别：仅复现，机制/方法归因不适用。统计与预算：官方全部50task，任务聚类，接受有限精度。工程可信：待验证。结果验收：上述计数/完整性/成本及条件决策已冻结，不要求命中论文数值。

Gate1：待独立审查，提出者不冒充独立审查。Gate2：待实现/动态预检及ENGINEERING_VALIDATION.md。Gate3：未开始，交付RESULTS.md/json/csv、RESEARCH_DECISION.md并同步四记录入口。工程与正式授权已具备，只有必要门通过后推进。

## v1.1 独立审查修订

v1.0保留。审查发现缺失环境seed与Push-T源episode依赖，已补明确overlay及聚类；合法inactive NaN不作工程失败。环境补种子为公开协议补充，不宣称论文原始随机过程逐字一致。on/off分别独立进程、同卡完整原始输入/轨迹核对。必要异议待审查者复核。

Bootstrap规则：10000次，固定分析seed20261123；FourRoom均匀重采样50 task簇，Push-T均匀重采样21源episode簇，簇内保留全部窗口和三个模型，重采样总成功/总窗口模型数的比率，百分位95%描述性区间。报告原始每窗口权重与簇大小，不将不同配置差当成纯层级因果效应。每task独立worker新进程加载模型，与当前脚本复用同一模型的分块工程组织不同；保留相同求解器seed=model+task、官方task/env reset/callables与原生World步进，披露该组织差异。

## v1.2工程修订（原始失败保留）

首次工程FourRoom在reset阶段0物理步失败：Gymnasium 1.2拒绝np.int64 seed列表元素。worker仅将已断言的numpy seed数组转换为Python int列表再调用原生reset；数值/种子规则/任务不改。并行Push-T尚未步进时因管理器安全退出而终止，不计模型失败。旧代码、manifest、JOBS/退出快照在history/engineering_v1_1，旧attempt/log保留；新工程key后缀V12，不覆盖/自动重试。属于工程实现修复，0新增已完成步，不重置原24h/工程2h截止或3000工程总限；正式仍0。

## v1.3工程运行环境补充

v1.2两配置均在第一次forward、0物理步时因确定性CuBLAS需要CUBLAS_WORKSPACE_CONFIG失败。所有旧回执/日志/attempt保留；设置:4096:8（不关闭确定性），新工程keyV13，候选/模型/任务/种子/预算不改。两次失败均0步，24h/工程2h原截止不重置。旧代码/manifest在history/engineering_v1_2。

## v1.4调度并发修订｜2026-11-23T15:49:42+08:00

用户要求提高worker并发以充分利用显卡。当前两卡各约1.8/32GiB显存、GPU利用率81—82%，48核CPU负载约4.3、可用内存约230GiB；原每卡2偏保守。将正式调度并发改为每卡4、共8，复用controller已有CONFIG热读取。原任务450、各方法/模型/任务/RNG/候选/迭代/物理步/24h原截止/64GiB产物/128GiB保留均不变，无新回合或重复。

只短暂停调度器以原子更新CONFIG与协议SHA，现有worker不中断；待所有现有worker完成初始化后更新，旧配置/协议manifest/资源快照保留history/concurrency_v1_3_to_v1_4，已完成回执SHA登记并验证。CODE_MANIFEST、模型、normalizer、任务SHA不变。新增并发只派发冻结pending清单；新增8worker启动/物理步、内存显存与异常状态由一次验收记录。不同并发墙钟不能直接比较算法效率，按实际执行profile披露。无收益查看或调参，无自动SHSE。用户本轮明确要求覆盖本项资源调整，无需重复授权。
