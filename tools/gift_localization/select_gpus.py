"""Resolve idle GPU indices/UUIDs with nvidia-smi before launching the job."""
import argparse
import subprocess
import sys


def query(field):
    return subprocess.check_output(
        ['nvidia-smi', field, '--format=csv,noheader,nounits'], text=True).splitlines()


def main(requested, count=None):
    busy = set(query('--query-compute-apps=gpu_uuid'))
    entries = [line.replace(' ', '').split(',')
               for line in query('--query-gpu=index,uuid,memory.used,utilization.gpu')]
    idle = [uid for _, uid, used, utilization in entries
            if uid not in busy and int(used) < 200 and int(utilization) == 0]
    mapping = {alias: uid for index, uid, _, _ in entries for alias in (index, uid)}
    if requested == 'auto':
        selected = idle
    else:
        candidates = []
        for alias in requested.split(','):
            uid = mapping.get(alias.strip())
            if uid is None or (count is None and uid not in idle):
                sys.exit(f'Requested GPU {alias} is busy or unavailable.')
            if uid in candidates:
                sys.exit(f'Requested GPU {alias} more than once.')
            candidates.append(uid)
        if count is not None and len(candidates) < count:
            sys.exit(f'Requested {count} GPUs from only {len(candidates)} candidates.')
        selected = [uid for uid in candidates if uid in idle]
    if count is not None and len(selected) < count:
        print(f'{len(selected)}/{count} required GPUs idle.', file=sys.stderr)
        sys.exit(3)
    if not selected:
        sys.exit('No idle GPU found. Check nvidia-smi and retry.')
    print(','.join(selected[:count]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('requested', help='auto or comma-separated GPU indices or UUIDs')
    parser.add_argument('--count', type=int, help='select this many idle candidates')
    args = parser.parse_args()
    if args.count is not None and args.count < 1:
        parser.error('--count must be positive')
    main(args.requested, args.count)
