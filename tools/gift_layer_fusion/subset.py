"""Write the same deterministic pilot split for all model variants."""
import argparse
import random
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('source', type=Path)
parser.add_argument('destination', type=Path)
parser.add_argument('images', type=int)
args = parser.parse_args()
ids = sorted({line.strip() for line in args.source.read_text().splitlines() if line.strip()})
if not 1 <= args.images <= len(ids):
    parser.error(f'images must be between 1 and {len(ids)}')
chosen = random.Random(1201).sample(ids, args.images)
manifest = '\n'.join(chosen) + '\n'
if args.destination.exists():
    if args.destination.read_text() != manifest:
        raise SystemExit(f'Existing split differs at {args.destination}')
else:
    args.destination.write_text(manifest)
