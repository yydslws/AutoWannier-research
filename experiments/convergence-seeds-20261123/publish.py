from common import *
import shutil

def publish():
 repo=BASE.parent.parent/'AutoWannier';target=repo/'experiments/convergence-seeds-20261123'
 def git(*args):return subprocess.check_output(['git',*args],cwd=repo,text=True).strip()
 assert git('branch','--show-current')=='dev-lws'
 files=[]
 for name in ['RESULTS.md','summary.json','receipts.json.gz','GaSe-diagnosis.json','audit.json','complete.json','source.json','submission.json','validation.log','FINDINGS.md','Omega-vs-development.png','endpoint-audit.json']:
  if not (BASE/name).exists():
   assert name in ['FINDINGS.md','Omega-vs-development.png','endpoint-audit.json'];continue
  dest=target/('validation.txt' if name=='validation.log' else name);shutil.copyfile(BASE/name,dest);files.append(str(dest.relative_to(repo)))
 git('add','--',*files);git('-c','user.name=Codex','-c','user.email=codex@openai.com','commit','--only','-m','Report development convergence, eight-seed stability and GaSe rank diagnosis','--',*files)
 outcomes={};commit=git('rev-parse','HEAD')
 for name,url in [('main_repository','https://github.com/RJ-Xue/AutoWannier.git'),('research_repository','https://github.com/yydslws/AutoWannier-research.git')]:
  r=subprocess.run(['git','-c','http.version=HTTP/1.1','push',url,'dev-lws:dev-lws'],cwd=repo,timeout=120,capture_output=True,text=True)
  remote=subprocess.run(['git','ls-remote',url,'refs/heads/dev-lws'],cwd=repo,timeout=60,capture_output=True,text=True)
  outcomes[name]=dict(success=r.returncode==0 and remote.returncode==0 and remote.stdout.split()[0]==commit,output=r.stdout+r.stderr,remote_head=remote.stdout.strip())
 dump(BASE/'publication.json',dict(commit=commit,outcomes=outcomes));assert all(x['success'] for x in outcomes.values())

if __name__=='__main__':
 try:
  deadline=time.monotonic()+6*3600
  while not (BASE/'complete.json').exists():
   if (BASE/'final.exit').exists() and (BASE/'final.exit').read_text().strip()!='0':raise RuntimeError('finalization failed')
   if time.monotonic()>deadline:raise TimeoutError('publisher deadline')
   time.sleep(20)
  publish()
 except Exception as e:dump(BASE/'publication-error.json',dict(error=str(e)));raise
