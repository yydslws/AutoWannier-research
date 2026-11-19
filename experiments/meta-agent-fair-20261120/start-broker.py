"""Launch bounded broker detached from interactive PTY/turn lifetime."""
from common import *
import subprocess
assert not (BASE/'api-queue/shutdown.json').exists()
log=BASE/'api-queue/broker-recovery.log';log.parent.mkdir(parents=True,exist_ok=True)
with log.open('ab') as f:
 p=subprocess.Popen([sys.executable,str(HERE/'llm_broker.py')],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
dump(BASE/'api-queue/recovery-launch.json',dict(pid=p.pid,start=time.time(),max_hours=24,log=str(log)));print('bounded broker PID',p.pid)
