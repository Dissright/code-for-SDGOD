"""Select an idle GPU before importing CUDA libraries."""
import os
import subprocess


def pick_idle_gpu():
    def query(args):
        return subprocess.check_output(['nvidia-smi', args, '--format=csv,noheader,nounits'], text=True).splitlines()
    busy = set(s.strip() for s in query('--query-compute-apps=gpu_uuid'))
    for line in query('--query-gpu=uuid,memory.used,utilization.gpu'):
        uuid, memory, usage = (s.strip() for s in line.split(','))
        if int(memory) < 200 and int(usage) == 0 and uuid not in busy:
            os.environ['CUDA_VISIBLE_DEVICES'] = uuid
            print('Selected idle device', uuid, flush=True)
            return
    raise RuntimeError('No idle GPU available')
