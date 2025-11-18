# HRNet 无数据增强消融实验配置
_base_ = ['../configs/body_2d_keypoint/topdown_heatmap/mpii/td-hm_hrnet-w32_8xb64-210e_mpii-256x256.py']

# 修改训练管道 - 移除数据增强
train_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    # 移除 RandomFlip 和 RandomBBoxTransform
    dict(type='TopdownAffine', input_size=(256, 256)),
    dict(type='GenerateTarget', encoder=dict(
        type='MSRAHeatmap', input_size=(256, 256), heatmap_size=(64, 64), sigma=2)),
    dict(type='PackPoseInputs')
]

# 更新数据加载器
train_dataloader = dict(
    dataset=dict(pipeline=train_pipeline)
)

# 实验标识
experiment_name = 'hrnet_no_augmentation_ablation'
