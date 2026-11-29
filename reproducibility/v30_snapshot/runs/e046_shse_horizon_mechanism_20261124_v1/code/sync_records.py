"""Append finite lifecycle snapshots; never launch or inspect any other job."""
from io_utils import *


def sync(stage):
    import fcntl
    docs = W / 'runtime/repo/docs'
    status = read(ROOT/'STATUS.json') if (ROOT/'STATUS.json').exists() else {}
    results = read(ROOT/'RESULTS.json') if (ROOT/'RESULTS.json').exists() else {}
    stamp = now()
    scope = ('用户授权按既有ICML设计实施；双V100S各最多8worker，冻结AntMaze官方50任务/三checkpoint的同状态机制面板。'
             'H1刷新/H2刷新/H2原续段与预定H2+，20步局部后果，不是350步成功率。'
             '启动验收后助手停止监控；有限队列只做固定预算/故障保护与最终报告，无自动训练/扩样/下一阶段。')
    line = (f'{stamp} E046 {stage}。{scope} '
            f'阶段={status.get("phase", "准备")}，完成源状态={status.get("completed", 0)}/{status.get("planned", "待冻结")}；'
            f'记录物理步={status.get("physical_steps", status.get("interaction_steps", 0))}/24000。'
            '以上为落盘历史快照，非阅读时实时状态。')
    link = '../../../runs/e046_shse_horizon_mechanism_20261124_v1/QUERY_zh.md'
    entry = f'\n\n### {stamp}：E046 {stage}\n\n{line}\n\n[查询入口]({link})；'
    entry += ('SOURCE_AUDIT/SOURCES保存结构性缺失与来源SHA；统计按task聚类、固定三模型，'
              '正式首要比较H1R−H2R/H2T−H2R，97.5%区间，工程记录不混入正式。'
              '完整源恢复、dense及H2+工程门、独立审查与版本见实验目录；局部/预测结果不能直接晋升部署。\n')
    with (docs/'.EXPERIMENT_LOG.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for filename in ('RESEARCH_STATE.md','RESEARCH_DECISIONS.md','EXPERIMENT_LOG.md','EXPERIMENT_SUMMARY.md'):
            p=docs/filename
            old=p.read_text()
            first,rest=old.split('\n',1)
            tmp=p.with_name(p.name+f'.e046.{os.getpid()}.tmp')
            tmp.write_text(first+'\n\n> '+line+f' [查询]({link})。\n'+rest+entry)
            tmp.replace(p)
    write(ROOT/'LAST_RECORD_SYNC.json',dict(updated=stamp,stage=stage,status_snapshot=status))


if __name__ == '__main__':
    import sys
    sync(sys.argv[1])
