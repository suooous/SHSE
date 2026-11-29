from io_utils import *
import fcntl

def sync(state):
 with (W/'runtime/E041_RECORDS.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  details=''
  if (ROOT/'RESULTS.json').exists():
   r=read(ROOT/'RESULTS.json');details=f"新增完整{r['new_completed']}/750，task块{r['full_task_clusters']}/50；结论{r['decision']}。"
  entry=f"\n\n### {now()}：E041 {state}\n\n仅N2/N1/O2/R1/P1，官方50×模型42/43/44，A1 root42/env42+task/planner=model+task，两卡各8worker，350步；无训练。复用E040三历史对照，正式750新回合。{details}固定36h含工程3h、总≤271250步/工程5000、128GiB且保留128GiB，无自动重试/扩样/恢复。用户授权启动后助手不监控，管理器仅有限队列与故障/预算保护。结果入口：[E041](../../../runs/{ROOT.name}/QUERY_zh.md)。本条是落盘历史快照。\n"
  for name in ('RESEARCH_STATE.md','RESEARCH_DECISIONS.md','EXPERIMENT_LOG.md','EXPERIMENT_SUMMARY.md'):
   p=W/'runtime/repo/docs'/name
   with p.open('a') as f:f.write(entry)
