"""Bounded login-node publisher; never reruns a scientific phase."""
from common import *
import gzip

def publish():
 repo=BASE.parent.parent/'AutoWannier';target=repo/'experiments/structured-controls-20261122'
 def git(*args):return subprocess.check_output(['git',*args],cwd=repo,text=True).strip()
 assert git('branch','--show-current')=='dev-lws'
 sources={'RESULTS.md':'RESULTS.md','summary.json':'results-summary.json','audit.json':'audit.json','complete.json':'complete.json','source.json':'run-source.json','submission.json':'submission.json','holdout-evaluation/results.json':'test-results.json','holdout-evaluation/complete.json':'test-complete.json','results.xlsx':'results.xlsx'}
 for folder,name in [('search','search-trajectories.json.gz'),('confirm','confirmation-results.json.gz'),('seven','seven-window-results.json.gz')]:
  data={str(p.relative_to(BASE)):load(p) for p in (BASE/folder).rglob('complete.json')}
  (BASE/name).write_bytes(gzip.compress(json.dumps(data,ensure_ascii=False,allow_nan=False).encode(),mtime=0));sources[name]=name
 files=[]
 for source,name in sources.items():
  data=(BASE/source).read_bytes();dest=target/name
  assert not dest.exists() or dest.read_bytes()==data,'Conflicting artifact '+name
  dest.write_bytes(data);files.append(str(dest.relative_to(repo)))
 git('add','--',*files);git('-c','user.name=Codex','-c','user.email=codex@openai.com','commit','--only','-m','Report structured controls and seven paired A window checks','--',*files)
 commit=git('rev-parse','HEAD');outcomes={}
 for name,url in [('main_repository','https://github.com/RJ-Xue/AutoWannier.git'),('research_repository','https://github.com/yydslws/AutoWannier-research.git')]:
  try:
   result=subprocess.run(['git','-c','http.version=HTTP/1.1','push',url,'dev-lws:dev-lws'],cwd=repo,timeout=90);outcomes[name]=dict(success=result.returncode==0)
  except Exception as e:outcomes[name]=dict(success=False,error=str(e))
 dump(BASE/'publication.json',dict(commit=commit,outcomes=outcomes))
 assert all(v['success'] for v in outcomes.values()),'Regular push failed; local artifacts preserved'

def main():
 deadline=time.monotonic()+12*3600;dump(BASE/'publication-status.json',dict(state='waiting_for_final',pid=os.getpid()))
 try:
  while time.monotonic()<deadline:
   if (BASE/'complete.json').exists():publish();dump(BASE/'publication-status.json',dict(state='complete'));return
   if (BASE/'final.exit').exists() and (BASE/'final.exit').read_text().strip()!='0':raise RuntimeError('Scientific final job failed; no automatic reopening')
   time.sleep(30)
  raise TimeoutError('12-hour publication deadline')
 except Exception as e:dump(BASE/'publication-status.json',dict(state='needs_attention',error=str(e)));raise
if __name__=='__main__':main()
