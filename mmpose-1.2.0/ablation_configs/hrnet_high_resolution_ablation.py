# HRNet 高分辨率输入消融实验配置
_base_ = ['../configs/body_2d_keypoint/topdown_heatmap/mpii/td-hm_hrnet-w32_8xb64-210e_mpii-256x256.py']

# 修改编码器设置为高分辨率
codec = dict(
    type='MSRAHeatmap', 
    input_size=(384, 384),  # 提高到384x384
    heatmap_size=(96, 96),  # 相应提高热图分辨率
    sigma=3  # 调整sigma值
)

# 修改训练管道
train_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='RandomFlip', direction='horizontal'),
    dict(type='RandomBBoxTransform', shift_prob=0),
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='GenerateTarget', encoder=codec),
    dict(type='PackPoseInputs')
]

val_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='PackPoseInputs')
]

# 更新模型配置
model = dict(
    head=dict(decoder=codec)
)

# 更新数据加载器
train_dataloader = dict(
    batch_size=8,  # 减少batch size以适应更大的输入
    dataset=dict(pipeline=train_pipeline)
)

val_dataloader = dict(
    batch_size=8,
    dataset=dict(pipeline=val_pipeline)
)

test_dataloader = val_dataloader

# 实验标识
experiment_name = 'hrnet_high_resolution_ablation'
