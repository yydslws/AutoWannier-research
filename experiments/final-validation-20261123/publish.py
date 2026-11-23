from common import *
import shutil,gzip

def publish():
 repo=BASE.parent.parent/'AutoWannier';target=repo/'experiments/final-validation-20261123'
 def git(*args):return subprocess.check_output(['git',*args],cwd=repo,text=True).strip()
 assert git('branch','--show-current')=='dev-lws';done=load(BASE/'complete.json');assert done['success']
 for n,h in done['artifacts_sha256'].items():assert sha(BASE/n)==h
 sources={'RESULTS.md':'RESULTS.md','summary.json':'summary.json','results.xlsx':'results.xlsx','receipts.json.gz':'receipts.json.gz','registration.json':'registration.json','point-registration.json':'point-registration.json','source.json':'run-source.json','submission.json':'submission.json','freeze.json':'freeze.json','audit-before-scoring.json':'audit-before-scoring.json','complete.json':'complete.json','scoring/results.json':'test-results.json','scoring/opened.json':'opened.json','scoring/complete.json':'scoring-complete.json','validation.log':'validation.txt','python-validation.log':'python-validation.txt','protocol-validation.log':'protocol-validation.txt'}
 dft={m:load(BASE/'dft'/m/'result.json') for m in NEW};dump(BASE/'new-dft-results.json',dft);sources['new-dft-results.json']='new-dft-results.json'
 files=[]
 for source,name in sources.items():
  src=BASE/source
  if source=='point-registration.json':src=Path(load(BASE/'source.json')['root'])/'experiments/final-validation-20261123/point-registration.json'
  dest=target/name;shutil.copyfile(src,dest);files.append(str(dest.relative_to(repo)))
 git('add','--',*files);git('-c','user.name=Codex','-c','user.email=codex@openai.com','commit','--only','-m','Report preregistered sixteen-material final validation on new holdout','--',*files)
 commit=git('rev-parse','HEAD');state=dict(commit=commit,outcomes={});dump(BASE/'publication.json',state)
 destinations=[('main_repository','https://github.com/RJ-Xue/AutoWannier.git'),('research_repository','https://github.com/yydslws/AutoWannier-research.git')]
 for name,url in destinations:
  result=dict(success=False)
  for attempt in range(6):
   try:
    r=subprocess.run(['git','-c','http.version=HTTP/1.1','push',url,commit+':refs/heads/dev-lws'],cwd=repo,capture_output=True,text=True,timeout=75)
    result=dict(success=False,attempt=attempt+1,output=r.stdout+r.stderr)
    if r.returncode==0:
     v=subprocess.run(['git','ls-remote',url,'refs/heads/dev-lws'],cwd=repo,capture_output=True,text=True,timeout=40)
     if v.returncode==0 and v.stdout.split()[0]==commit:result.update(success=True,verified_head=commit);break
   except Exception as e:result=dict(success=False,attempt=attempt+1,error=str(e))
   if attempt<5:time.sleep(30)
  state['outcomes'][name]=result;dump(BASE/'publication.json',state)
 assert all(v['success'] for v in state['outcomes'].values()),'Regular push needs attention'

if __name__=='__main__':
 try:
  deadline=time.monotonic()+64*3600;dump(BASE/'publication-status.json',dict(state='waiting_for_science',pid=os.getpid()))
  while not (BASE/'complete.json').exists():
   for name in ['validate','prepare','freeze','score','report']:
    p=BASE/(name+'.exit')
    if p.exists() and p.read_text().strip()!='0':raise RuntimeError(name+' job failed; no automatic scientific reopening')
   if time.monotonic()>deadline:raise TimeoutError('64-hour publisher deadline')
   time.sleep(30)
  publish();dump(BASE/'publication-status.json',dict(state='complete'))
 except Exception as e:dump(BASE/'publication-status.json',dict(state='needs_attention',error=str(e)));raise
