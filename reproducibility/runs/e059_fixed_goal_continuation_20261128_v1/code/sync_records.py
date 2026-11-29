"""Append lifecycle snapshots without querying or managing any other experiment."""
from io_utils import *


def sync(stage):
    status=read(ROOT/'STATUS.json');stamp=now()
    message=f"E059：{stage}；固定300源×T/F/R，唯一主要T−F。保存完成量{status['completed']}/{status['planned']}，每卡最多8worker。无自动重试/扩样/后续实验；这是有限队列落盘快照，不是助手持续监控。科学判断等待用户查询复核。"
    link='../../../runs/e059_fixed_goal_continuation_20261128_v1/QUERY_zh.md'
    docs=W/'runtime/repo/docs'
    entry=f'\n\n### {stamp} {message}\n\n[查询入口]({link})。\n'
    import fcntl
    with (docs/'.EXPERIMENT_LOG.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name in ('EXPERIMENT_LOG.md','EXPERIMENT_SUMMARY.md','RESEARCH_DECISIONS.md'):
            with (docs/name).open('a') as f:f.write(entry)
        path=docs/'RESEARCH_STATE.md';old=path.read_text();first,rest=old.split('\n',1)
        path.write_text(first+f'\n\n> {stamp} {message} [查询]({link})。\n'+rest)
    write(ROOT/'LAST_RECORD_SYNC.json',dict(updated=stamp,stage=stage,status_snapshot=status))
