"""Samples and interventions shared by extraction and analysis."""
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
import pickle
import numpy as np

BLOCKS=(7,15,23)
SLOTS=(0,2,3)
SLOT_GRID=(160,40,20)
CLASSES=('bus','bike','car','motor','person','rider','truck')
CONDITIONS=('blur','clean',
            *[f'd{s}_r{t}' for s in BLOCKS for t in BLOCKS],
            *[f'matched{s}_r15' for s in BLOCKS],
            'shift15_r15')


def load_sample():
    with (OUT.parent/'size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    assert tuple(dump['classes'])==CLASSES
    items=sorted(zip(dump['paths'],dump['results']),key=lambda row:Path(row[0]).name)
    previous=set(np.random.default_rng(20261129).choice(len(items),256,replace=False))
    available=sorted(set(range(len(items)))-previous)
    idx=sorted(np.random.default_rng(15457).choice(available,256,replace=False))
    return items,np.array(idx)
