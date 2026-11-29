"""Append stage records; never overwrite previous scientific judgments."""
from io_utils import *
import fcntl

def sync(stage):
 status=read(ROOT/'STATUS.json') if (ROOT/'STATUS.json').exists() else {}
 text=f'### {now()}：E040 {stage}\n\n'
 text+='原生子目标限时保持/反馈释放：B/FIXED/FEEDBACK各150，官方50共享task×三固定模型42/43/44，350步。A1 root42初态，env seed=42+task，planner seed=model+task，同task GPU=task%2；20步窗口，中点仅一次e>m释放，无训练/扩库/阈值扫描。共同原生与备用求解只保证机会可比，不宣称精确等计算；目标身份与剩余时域联合干预。\n\n'
 text+=f"本次落盘快照：{status.get('state','prepared')} / {status.get('phase','not_started')}，完整{status.get('completed',0)}/{status.get('planned',0)}，failure={status.get('failure')}；该时间快照不是持续实时状态。\n\n"
 if stage in ('正式完成','有限退出未完成') and (ROOT/'RESULTS.json').exists():
  r=read(ROOT/'RESULTS.json');text+='逐模型成功/完成：'+json.dumps(r['by_model'],ensure_ascii=False)+'。配对差、救损、50task聚类98.333%区间及成本见结果，未完成不计失败。'+r['decision']+'。\n\n'
 text+='预算24h含工程2h、双V100S每卡≤8worker、工程≤2500/总≤162250物理步、128GiB并保留64GiB。用户已明确授权实现/预检/有限正式执行；无自动重试/恢复/扩样或下一阶段。启动验收后助手不持续监控，队列仅预算/故障保护，结果由用户按需查询。详见[E040入口](../../../runs/e040_subgoal_commitment_20261122_v1/QUERY_zh.md)。\n'
 docs=W/'runtime/repo/docs'
 with (docs/'.EXPERIMENT_LOG.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  for name in ('RESEARCH_STATE.md','RESEARCH_DECISIONS.md','EXPERIMENT_LOG.md','EXPERIMENT_SUMMARY.md'):
   with (docs/name).open('a') as f:f.write('\n\n'+text)
 write(ROOT/f'RECORD_SYNC_{stage}.json',dict(updated=now(),stage=stage))
