"""Launch bounded read-only inference workers on idle GPUs, with model-specific imports."""
import os
import subprocess
import sys
import time
from pathlib import Path

out=Path(__file__).resolve().parent
root=out.parents[1]
cache=root.parent/'tmp/gift_probe_cache'
jobs=[(m,s) for s in ('fit','0','1') for m in ('gift','base') if not (out/f'{m}_{s}.npz').exists()]
active={}
def idle():
    cmd=['nvidia-smi','--format=csv,noheader,nounits']
    proc=subprocess.check_output(cmd+['--query-compute-apps=gpu_uuid'],text=True)
    busy=set(proc.split())|set(active)
    status=subprocess.check_output(cmd+['--query-gpu=uuid,memory.used,utilization.gpu'],text=True)
    return [u for u,mem,pct in (map(str.strip,line.split(',')) for line in status.splitlines())
            if int(mem)<200 and int(pct)==0 and u not in busy]
try:
    while jobs or active:
        for u,(p,log,key) in list(active.items()):
            code=p.poll()
            if code is None:
                continue
            del active[u]
            log.close()
            if code:
                raise RuntimeError(f'{key} exited with {code}; see log in {out}')
            print('completed',key,flush=True)
        for u in idle() if jobs else []:
            ready = [i for i, (m, s) in enumerate(jobs)
                     if s == 'fit' or (out/f'{m}_fit.npz').exists()]
            if not ready:
                break
            m,s=jobs.pop(ready[0])
            key=f'{m}_{s}'
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,PYTHONDONTWRITEBYTECODE='1',
                     TMPDIR=str(cache),XDG_CACHE_HOME=str(cache),MPLCONFIGDIR=str(cache/'matplotlib'),
                     CUDA_CACHE_PATH=str(cache/'cuda'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                     PYTHONPATH=str(root if m=='base' else root.parent/'GIFT'))
            log=(out/f'{key}.log').open('w')
            p=subprocess.Popen([sys.executable,str(out/'extract.py'),m,s],env=env,
                               stdout=log,stderr=subprocess.STDOUT)
            active[u]=(p,log,key)
            print('started',key,u,flush=True)
        if active or jobs:
            time.sleep(3)
finally:
    for p,log,key in active.values():
        if p.poll() is None:
            p.terminate()
        p.wait()
        log.close()
