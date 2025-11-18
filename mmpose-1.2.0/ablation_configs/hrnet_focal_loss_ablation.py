# HRNet Focal Loss 消融实验配置
_base_ = ['../configs/body_2d_keypoint/topdown_heatmap/mpii/td-hm_hrnet-w32_8xb64-210e_mpii-256x256.py']

# 修改损失函数为 Focal Loss
model = dict(
    head=dict(
        loss=dict(
            type='FocalLoss', 
            use_target_weight=True,
            alpha=2.0,
            gamma=2.0,
            loss_weight=1.0
        )
    )
)

# 实验标识
experiment_name = 'hrnet_focal_loss_ablation'
