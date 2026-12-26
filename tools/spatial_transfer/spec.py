from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'work_dirs'
GIFT=ROOT.parent/'GIFT'
OUT=WORK/'spatial_transfer'
VIEWS=('clean','defocus','low_contrast','color_cast')
ORDER=np.random.default_rng(7281).permutation(996)
STAGES=('b7','b11','b15','b23')
STEP=8
VERSION='spatial_v1'
# A single axis per image. Randomization independent of image content and category.
SHIFTS=np.tile([[4,0],[-4,0],[0,4],[0,-4]],(249,1))
np.random.default_rng(614).shuffle(SHIFTS)
READS=('cos','centered')
METRICS=('exact','near','inside','old','gap','distance','peer')
DETECTION=('best_iou','hit50','true_score','correct')
