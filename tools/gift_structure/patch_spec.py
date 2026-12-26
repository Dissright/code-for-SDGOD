import numpy as np
from structure import VIEWS, OUT

DEST = OUT/'patch_replay'
FIRST,STEP = 384,8
VERSION = 'gift_patch_v1'
MODES = ('length','direction','both','shift','scale')


def validate(z,ids):
    assert z['version']==VERSION
    np.testing.assert_array_equal(z['idx'],ids)
    np.testing.assert_array_equal(z['modes'],MODES)
    np.testing.assert_array_equal(z['views'],VIEWS[1:])
    assert z['errors'].shape==(len(ids),3,2) and z['checks'].shape==(2,3)
    assert (z['errors']<[.002,1e-5]).all() and (z['checks']<[.002,1e-5,1e-5]).all()
    assert z['reconstruction'].max()<1e-4
