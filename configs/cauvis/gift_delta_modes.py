"""Restore adapter DropPath after validation for both arms of the paired experiment."""
_base_ = './gift_delta.py'
model = dict(backbone=dict(type='GIFTTrainableDINOv2'))
