# HRNet-W18 消融实验配置 (网络宽度消融)
_base_ = ['../configs/body_2d_keypoint/topdown_heatmap/mpii/td-hm_hrnet-w32_8xb64-210e_mpii-256x256.py']

# 修改模型配置为 W18
model = dict(
    backbone=dict(
        extra=dict(
            stage1=dict(
                num_modules=1,
                num_branches=1,
                block='BOTTLENECK',
                num_blocks=(4, ),
                num_channels=(64, )),
            stage2=dict(
                num_modules=1,
                num_branches=2,
                block='BASIC',
                num_blocks=(4, 4),
                num_channels=(18, 36)),  # W18: 基础通道数为18
            stage3=dict(
                num_modules=4,
                num_branches=3,
                block='BASIC',
                num_blocks=(4, 4, 4),
                num_channels=(18, 36, 72)),  # W18: 18, 36, 72
            stage4=dict(
                num_modules=3,
                num_branches=4,
                block='BASIC',
                num_blocks=(4, 4, 4, 4),
                num_channels=(18, 36, 72, 144))),  # W18: 18, 36, 72, 144
        init_cfg=dict(
            type='Pretrained',
            checkpoint='https://download.openmmlab.com/mmpose/'
            'pretrain_models/hrnet_w18-f020d72a.pth'),
    ),
    head=dict(
        in_channels=18,  # 修改输入通道数为18
    ))

# 实验标识
experiment_name = 'hrnet_w18_width_ablation'
