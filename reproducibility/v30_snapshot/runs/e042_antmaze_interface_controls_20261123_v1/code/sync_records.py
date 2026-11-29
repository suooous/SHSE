from io_utils import *
import fcntl

def sync(state):
    with (W/'runtime/repo/docs/.EXPERIMENT_LOG.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        details=''
        if (ROOT/'RESULTS.json').exists():
            r=read(ROOT/'RESULTS.json');details=f"新增完整{r['new_completed']}/300，task块{r['full_task_clusters']}/50，结论{r['decision']}。"
        entry=f"\n\n### {now()}：E042 {state}\n\n两个接口对照A1原生h1路由/A2合理局部目标，各官方50×三模型42/43/44，共300正式新回合。历史N1为共同主参考，B/F上下文复用；不重复计数。root42/env42+task/planner=model+task，350步，双卡各≤8worker。{details}用户授权工程/正式执行，启动验收后助手不持续监控；有限队列仅做预算/故障保护和完成报告。12h含工程≤2h、总≤111500步/工程失败≤5000、产物64GiB且保留128GiB，无自动重试/恢复/扩样或下一阶段。结果入口：[E042](../../../runs/{ROOT.name}/QUERY_zh.md)。本条为落盘历史快照。\n"
        for name in ('RESEARCH_STATE.md','RESEARCH_DECISIONS.md','EXPERIMENT_LOG.md','EXPERIMENT_SUMMARY.md'):
            with (W/'runtime/repo/docs'/name).open('a') as f:f.write(entry)
