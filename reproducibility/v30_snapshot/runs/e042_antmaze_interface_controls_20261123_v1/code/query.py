"""One snapshot only. No polling, retries, queue control, or results recomputation."""
from io_utils import *
import argparse

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--results',action='store_true');args=ap.parse_args()
 names=['STATUS.json','ENGINEERING_EXITED.json','ENGINEERING_VALIDATION.json','FORMAL_STARTED.json','FORMAL_EXITED.json','PIPELINE_EXITED.json']
 if args.results:names+=['RESULTS.json','RESEARCH_DECISION.json']
 result={'queried_at':now(),'read_only_single_snapshot':True,'files':{}}
 for name in names:
  path=ROOT/name
  if path.exists():result['files'][name]=read(path)
 if not result['files']:result['state']='not_started'
 text=json.dumps(clean(result),ensure_ascii=False,indent=2)
 print(text)
if __name__=='__main__':main()
