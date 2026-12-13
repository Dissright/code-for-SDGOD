_base_ = '../../configs/cauvis/gift_layer_fusion.py'

train_dataloader = dict(num_workers=0, persistent_workers=False,
                        dataset=dict(ann_file='mini_train4.txt', indices=2))
val_dataloader = dict(num_workers=0, persistent_workers=False,
                      dataset=dict(datasets=[dict(dataset, indices=2)
                                             for dataset in _base_.val_dataloader.dataset.datasets]))
default_hooks = dict(logger=dict(interval=1),
                     checkpoint=dict(interval=99, save_last=False))
