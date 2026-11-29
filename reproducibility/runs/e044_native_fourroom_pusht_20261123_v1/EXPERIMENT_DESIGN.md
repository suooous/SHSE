# E044｜公开代码原生入口：FourRoom L3 / Push-T L3、L2复现 v1.1

2026-11-23（北京时间），L2。用户明确授权：“我们多加的东西先不加上去，使用作者的配置运行一遍……两个卡，8个worker……请启动实验”。覆盖本次设计、工程与450正式评价；不需要重复确认。不启动SHSE/训练/扩样。

## 先尝试取消

E043三组已完整137/16/61各150，低于论文96.0/17.3/45.3%，但运行带额外环境seed overlay、逐task独立进程与数值确定性覆盖。文件审计可确认核心算法/官方参数一致，不能代替原生入口端到端评价。因此本次有新增决策价值；复用全部九公开对象与normalizer、原始50任务，不训练/下载扩充。

## 设计卡

- 科学问题/首要假设：撤回E043执行层补充后，原生公开代码评价是否出现足以改变基线可信度的成绩变化？整体协议比较，不单归seed。
- 最强竞争解释：环境reset(None)的一次随机实现差异、作者论文运行版本/依赖/平台差异，而非E043包装主因。一次重跑不能估随机方差或确证主因。
- 历史/决策：E043最终与两份L0审计docs/analysis/e043_protocol_deviation_20261123、e043_native_rerun_assessment_20261123；不追分调参。旧数据完整保留，单独结果身份。
- 干预：原生eval.py/原生run_planning_eval，默认chunk1、一模型一进程复用policy/model完成50任务。原task data没有seed，不添加，保留reset(None)。不调用random/np/torch seed、不设置deterministic/float32/TF32/cudnn开关、不保留E043 CUBLAS_WORKSPACE_CONFIG/PYTHONHASHSEED等额外数值环境覆盖。保留官方cfg.seed42/43/44及原chunk逻辑solver seed=base+task。
- 固定：Git97054ecaff83e13839195ec4b92d74c08a0127c5 tracked代码、原始task SHA、官方公开模型/normalizer。FourRoom L3 210步、224、50/200/200、h2/2/6；PushT L3 90步、25/50/200、h2/2/4；L2 90步、50/400、h2/8；90优化/原生早停/lr/动作项/噪声全不改。模型正常eval，原生step/callables/success使用，不能修原生_set_state多走0.01秒来迎合分数。只重定向文件路径和输出到新runs。
- 代码来源：独立导出该Git tracked源码到新run，只读快照；sha核验。通过runpy执行同一eval.py的__main__，被动记录器仅观察原生World/policy/solver调用，原native函数与输入输出保持，记录不得改变随机抽样、seed、动作/目标/优化。不能承诺作者论文实际commit或所有依赖相同，只称公开代码原生入口复现。
- 工程组：三配置seed42，各官方task0完整1回合=390步，独立新输出。真实默认RNG/数值设置、seed=None、solver seed42，原生chunk产物与记录动作/flags一致、必需记录/NaN mask/初态goal/原始文件SHA正确、内存/时间/存储通过。工程不按收益验收、不并入正式。另停止门独立PushT L3≤10步。工程总≤2000物理步含失败，总预算≤60500步。
- 入口等价性：源码逐字对照Git；实际runpy原生eval.py主入口调用原生run_planning_eval；被动hook不改入参/返回/随机性，不另建替代任务循环。工程记录native metrics/chunk与全程动作/终止步数吻合。环境None使不同进程无法逐轨迹on/off比较，本包不伪称已对新环境完成日志开关同轨迹检验。静态独立审查与原生单一路径为主要可信依据；必要异议未解决不正式。
- 样本：3配置×3模型42/43/44×50官方任务=450完整回合，58500正式步。FourRoom独立50task，PushT50窗口源21episode；模型嵌套。主要终点每seed成功数/率、总体均值±SE；描述性95% cluster ratio bootstrap10000次分析seed20261123（该分析seed不用于执行），均匀重采样源簇，保留簇内窗口/三模型。
- 比较：与E043和论文分别列绝对率及点差。E043/E044同task但环境随机实现不同，可做task/source簇描述差但非同物理RNG严格配对因果估计。只一次所有结果都报告，不多次reset(None)取最好、不以均值接近作为等效证明。
- 样本/效应：沿官方全50任务，不声称可检出5pp；没有人为最低提升验收门。CI宽或方向不一致时保留不确定性，不扩样。无训练/开发/调参/独立新任务声明；工程task0明确与正式分开产物但正式仍包含所有task0—49。
- 成败机制记录：引用docs/RSI_EXPERIMENT_RECORDING.md。每task保存原始输入/goal、真实seed及环境私有RNG、物理状态/干扰物控制器与计时、Python/NumPy/Torch/solver RNG；逐步动作/flags/物理诊断（特权仅记录）；每规划目标及候选初末/各轮cost/梯度norm与0/1/5/10/20/40/末动作快照、所选输出、实际调用/迭代/时间。记录无新forward/渲染。保存环境seed值不自动保证所有私有default_rng可重建；隐藏接触缓存没有恢复验收，不宣称完整resume。
- 资源：n16双V100S32GB，用户要求总8worker，每卡≤4；9个整模型job流水排队，尾部不足8自然下降，不拆task来填满。CPU OMP/MKL=1只限制线程调度，不torch数值策略。24h含工程≤2h，从首次GPU工程起；单模型job≤12h、无进展1800s退出；新run≤96GiB，磁盘保留≥128GiB；正式最多58500、工程≤2000、无训练更新。E043约2h13不可直接当新入口耗时承诺；按本包工程吞吐/显存实测再门控。
- STOP/失败：根STOP，记录器物理步边界/solve边界检查，controller停止新派发并SIGTERM所有子worker，原子保存部分chunk/last event/退出原因。正式任一异常停止派发，不自动重试/恢复；成功未完成分开。controller每30s快照进度/资源，用户查询时读中期成功数/率。结束自动汇总与事实记录，不自动科学晋升/SHSE。
- 条件决策：明显靠近论文→优先原生兼容实现，再单独判断确定性配对；仍接近E043→降低包装主因可信度，审作者版本/依赖而不重复取消seed追分；混合/不确定→保留适用边界，仅证据可改变决策时最小诊断。若发现恢复/normalizer/metric不符则拒绝基线。无论何结果不添加网络/训练。
- 不能声明：严格重现作者原GPU/原run、单独seed因果效应、一次不固定环境的方差、SHSE收益、部署加速/RSI。独立确认计划暂不适用，当前只忠实公开代码评价。

## 五项/三阶段

研究价值：补原生完整runner缺口；因果：整体协议，不拆单因子；统计预算：官方样本及正确聚类/硬上限；工程：待动态；结果验收：全450计数/成本/异常及条件决策冻结。
Gate1待独立审查；Gate2待被动记录/实际原生入口/资源/STOP验收；Gate3只有前门与授权均成立后有限执行。授权已覆盖后三阶段，无额外审批。结束同步研究状态/决策/详细与精简记录，旧结果不覆盖。

## v1.1被动记录器修正

首次工程两组在初次动作前0步因记录器把policy.env（原生vector env）当World读physical失败。已记录实际evaluate中的World引用给只读诊断，不改原生源码/入参/控制/RNG；新工程key后缀V11，旧attempt/log/manifest和协议保留history/engineering_v1_0。正式0，原24h/工程2h与2000步限不重置。
