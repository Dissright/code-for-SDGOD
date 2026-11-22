"""Supervise a training run so it can be started and left alone overnight.

The reading that decides whether the context adversary is worth four epochs --
whether it actually makes the risk harder -- is available after one. Sitting
out the remaining seven hours to learn the mechanism was inert wastes GPU time
and delays the next attempt, so this makes that call from the log rather than
from a person watching it.

It launches training, watches `vis_data/scalars.json`, stops early if the run
diverges or the adversary turns out to be inert or runaway, evaluates the
final checkpoint if the run completed, writes a verdict, and can power the
machine down afterwards.

Example:
    nohup python tools/unattended_run.py \
        --config configs/cauvis/contextdro_v2_dinov2_dinohead_bs2x8_sdgod.py \
        --work-dir work_dirs/contextdro_v2_4ep \
        --epochs 4 --test --shutdown > /dev/null 2>&1 &
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument(
        '--check-epoch',
        type=int,
        default=1,
        help='Judge the adversary once this epoch has finished.')
    parser.add_argument(
        '--min-gap',
        type=float,
        default=0.005,
        help='Abort if the mean context_risk_gap is below this and the gates '
             'have not moved. 0.005 is the band the enumerated version never '
             'left, so anything inside it is a repeat of that null result.')
    parser.add_argument(
        '--min-drift',
        type=float,
        default=0.02,
        help='How far a gate must leave its 0.5 start to count as trying. '
             'Both this and --min-gap must fail before aborting, so a weak '
             'but climbing adversary is left alone.')
    parser.add_argument(
        '--max-gap',
        type=float,
        default=0.60,
        help='Abort if the mean gap exceeds this: the adversary is dominating '
             'the objective and source accuracy will suffer.')
    parser.add_argument('--window', type=int, default=100,
                        help='Log entries averaged for every decision.')
    parser.add_argument('--poll', type=int, default=120,
                        help='Seconds between log inspections.')
    parser.add_argument('--test', action='store_true',
                        help='Evaluate the final checkpoint if training '
                             'completed without being aborted.')
    parser.add_argument('--shutdown', action='store_true',
                        help='Power the machine down when everything is done.')
    parser.add_argument('--shutdown-delay', type=int, default=120,
                        help='Grace period before powering down, so an ssh '
                             'session can cancel it.')
    return parser.parse_args()


class Journal:
    """Append-only progress log, also echoed to stdout."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __call__(self, message: str) -> None:
        stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        line = f'[{stamp}] {message}'
        print(line, flush=True)
        with open(self.path, 'a') as handle:
            handle.write(line + '\n')


def newest_scalars(work_dir: Path):
    """The scalars file of the most recently started run under work_dir."""
    candidates = list(work_dir.glob('*/vis_data/scalars.json'))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def read_rows(path: Path):
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # The final line can be caught mid-flush; it reappears whole
                # on the next poll.
                continue
    return rows


def mean_of(rows, key):
    values = [row[key] for row in rows
              if isinstance(row.get(key), (int, float))]
    return sum(values) / len(values) if values else None


def is_finite(value) -> bool:
    return isinstance(value, (int, float)) and value == value \
        and abs(value) != float('inf')


def terminate(proc, journal) -> None:
    """Stop the training process group, escalating if it ignores SIGTERM.

    The per-epoch checkpoint is already on disk by the time any verdict is
    reached, so nothing is lost by not letting it finish the epoch.
    """
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        proc.wait(timeout=180)
    except subprocess.TimeoutExpired:
        journal('SIGTERM ignored, sending SIGKILL')
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()


def supervise(proc, args, work_dir: Path, journal):
    """Watch the log until training ends or a verdict forces it to stop.

    Returns None if training was left to finish, otherwise the reason.
    """
    judged = False
    while proc.poll() is None:
        time.sleep(args.poll)
        path = newest_scalars(work_dir)
        if path is None:
            continue
        rows = read_rows(path)
        if not rows:
            continue
        latest = rows[-1]

        if not is_finite(latest.get('loss')):
            return f"diverged: loss is {latest.get('loss')}"

        epoch = latest.get('epoch', 0)
        adversarial = [r for r in rows if 'context_risk_gap' in r]
        if not adversarial:
            # Past the warmup the key must be there. Its absence means the
            # adversarial branch is never reached, which no amount of further
            # training will fix.
            if isinstance(epoch, int) and epoch > args.check_epoch:
                return ('context_risk_gap was never logged: the adversarial '
                        'branch is not running')
            continue
        window = adversarial[-args.window:]
        gap = mean_of(window, 'context_risk_gap')
        if gap is None:
            continue
        if gap > args.max_gap:
            return f'runaway adversary: mean gap {gap:.3f} over {args.max_gap}'

        if not judged and isinstance(epoch, int) and epoch > args.check_epoch:
            judged = True
            gain = mean_of(window, 'context_gain_gate')
            shift = mean_of(window, 'context_shift_gate')
            drift = max(abs((gain or 0.5) - 0.5), abs((shift or 0.5) - 0.5))
            journal(f'epoch {args.check_epoch} verdict: mean gap {gap:+.4f}, '
                    f'gates {gain:.3f}/{shift:.3f}, drift {drift:.3f}')
            if gap < args.min_gap and drift < args.min_drift:
                return (f'inert adversary: mean gap {gap:+.4f} below '
                        f'{args.min_gap} with gates still at their start')
            journal('adversary is doing something, letting the run finish')
    return None


def summarise(work_dir: Path, args, verdict, returncode, tested):
    path = newest_scalars(work_dir)
    rows = read_rows(path) if path else []
    adversarial = [r for r in rows if 'context_risk_gap' in r]
    window = adversarial[-args.window:]
    lines = [
        f'config      : {args.config}',
        f'work_dir    : {work_dir}',
        f'epochs asked: {args.epochs}',
        f'outcome     : {verdict or "training ran to completion"}',
        f'train rc    : {returncode}',
        f'last epoch  : {rows[-1].get("epoch") if rows else "unknown"}',
        f'last iter   : {rows[-1].get("iter") if rows else "unknown"}',
        f'final loss  : {mean_of(rows[-args.window:], "loss")}',
    ]
    if window:
        lines += [
            f'mean gap    : {mean_of(window, "context_risk_gap"):+.4f}',
            f'gain gate   : {mean_of(window, "context_gain_gate"):.3f}',
            f'offset gate : {mean_of(window, "context_shift_gate"):.3f}',
        ]
    else:
        lines.append('mean gap    : never logged (run stopped during warmup)')
    lines.append(f'evaluated   : {tested}')

    checkpoints = sorted(p.name for p in work_dir.glob('epoch_*.pth'))
    lines.append(f'checkpoints : {", ".join(checkpoints) or "none"}')

    text = '\n'.join(lines)
    (work_dir / 'UNATTENDED_SUMMARY.txt').write_text(text + '\n')
    return text


def main() -> int:
    args = parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    journal = Journal(work_dir / 'unattended.log')

    command = [
        sys.executable, 'tools/train.py', args.config,
        '--work-dir', str(work_dir), '--amp',
        '--cfg-options', f'train_cfg.max_epochs={args.epochs}',
    ]
    journal(f'launching: {" ".join(command)}')
    stdout = open(work_dir / 'train.stdout', 'w')
    # start_new_session gives the child its own process group, so a verdict can
    # take down the dataloader workers along with it.
    proc = subprocess.Popen(command, stdout=stdout,
                            stderr=subprocess.STDOUT, start_new_session=True)
    journal(f'training pid {proc.pid}, polling every {args.poll}s')

    try:
        verdict = supervise(proc, args, work_dir, journal)
    except KeyboardInterrupt:
        journal('interrupted by hand, stopping training')
        terminate(proc, journal)
        return 130

    if verdict is not None:
        journal(f'stopping early -- {verdict}')
        terminate(proc, journal)
    else:
        proc.wait()
        journal(f'training exited with code {proc.returncode}')

    tested = 'no'
    checkpoint = work_dir / f'epoch_{args.epochs}.pth'
    if args.test and verdict is None and proc.returncode == 0 \
            and checkpoint.exists():
        journal(f'evaluating {checkpoint.name} on all domains')
        with open(work_dir / 'test.stdout', 'w') as handle:
            code = subprocess.call(
                [sys.executable, 'tools/test.py', args.config,
                 str(checkpoint), '--work-dir', str(work_dir / 'test')],
                stdout=handle, stderr=subprocess.STDOUT)
        journal(f'evaluation exited with code {code}')
        tested = f'yes (rc {code}), see {work_dir / "test.stdout"}'
    elif args.test:
        journal('skipping evaluation: training did not finish cleanly')

    journal('summary:\n' + summarise(work_dir, args, verdict,
                                     proc.returncode, tested))

    if args.shutdown:
        journal(f'powering down in {args.shutdown_delay}s -- '
                f'kill {os.getpid()} to cancel')
        time.sleep(args.shutdown_delay)
        journal('shutting down now')
        # AutoDL's /usr/bin/shutdown is a plain script that stops the
        # container by killing supervisord. It takes no arguments and is not
        # systemd's shutdown, so it must be invoked bare and through a shell,
        # since the file carries no shebang.
        subprocess.call(['/bin/sh', '/usr/bin/shutdown'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
