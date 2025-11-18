# HRNet 配置文件详细分析

## 文件概述
`td-hm_hrnet-w32_8xb64-210e_mpii-256x256.py` 是一个用于 MPII 数据集的 HRNet-W32 人体姿态估计配置文件。

## 配置文件详细解析

### 1. 基础配置继承
```python
_base_ = ['../../../_base_/default_runtime.py']
```
- 继承默认运行时配置，包含基本的日志、检查点保存等设置

### 2. 训练配置
```python
train_cfg = dict(max_epochs=210, val_interval=10)
```
- **max_epochs=210**: 训练 210 个 epoch
- **val_interval=10**: 每 10 个 epoch 进行一次验证

### 3. 优化器配置
```python
optim_wrapper = dict(optimizer=dict(
    type='Adam',
    lr=5e-4,
))
```
- 使用 Adam 优化器
- 学习率设置为 5e-4 (0.0005)

### 4. 学习率调度策略
```python
param_scheduler = [
    dict(
        type='LinearLR', begin=0, end=500, start_factor=0.001,
        by_epoch=False),  # warm-up
    dict(
        type='MultiStepLR',
        begin=0,
        end=210,
        milestones=[170, 200],
        gamma=0.1,
        by_epoch=True)
]
```
- **LinearLR**: 前 500 步进行 warm-up，学习率从 0.001 倍逐渐增加到 1 倍
- **MultiStepLR**: 在第 170 和 200 个 epoch 时，学习率乘以 0.1

### 5. 自动学习率缩放
```python
auto_scale_lr = dict(base_batch_size=512)
```
- 根据实际批次大小自动调整学习率
- 基准批次大小为 512

### 6. 编码器设置
```python
codec = dict(
    type='MSRAHeatmap', 
    input_size=(256, 256), 
    heatmap_size=(64, 64), 
    sigma=2
)
```
- **MSRAHeatmap**: 使用 MSRA 风格的热图编码
- **input_size**: 输入图像尺寸 256×256
- **heatmap_size**: 输出热图尺寸 64×64
- **sigma=2**: 高斯核的标准差

### 7. 模型架构配置

#### 数据预处理器
```python
data_preprocessor=dict(
    type='PoseDataPreprocessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True
)
```
- 使用 ImageNet 的均值和标准差进行归一化
- 将 BGR 格式转换为 RGB

#### HRNet 骨干网络
```python
backbone=dict(
    type='HRNet',
    in_channels=3,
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
            num_channels=(32, 64)),
        stage3=dict(
            num_modules=4,
            num_branches=3,
            block='BASIC',
            num_blocks=(4, 4, 4),
            num_channels=(32, 64, 128)),
        stage4=dict(
            num_modules=3,
            num_branches=4,
            block='BASIC',
            num_blocks=(4, 4, 4, 4),
            num_channels=(32, 64, 128, 256))
    )
)
```

**HRNet 架构详解：**
- **Stage1**: 1个分支，64通道，使用 BOTTLENECK 块
- **Stage2**: 2个分支，32和64通道，使用 BASIC 块
- **Stage3**: 3个分支，32、64、128通道，重复4次模块
- **Stage4**: 4个分支，32、64、128、256通道，重复3次模块

#### 检测头
```python
head=dict(
    type='HeatmapHead',
    in_channels=32,
    out_channels=16,
    deconv_out_channels=None,
    loss=dict(type='KeypointMSELoss', use_target_weight=True),
    decoder=codec
)
```
- **in_channels=32**: 输入通道数（来自 HRNet 最高分辨率分支）
- **out_channels=16**: 输出通道数（MPII 数据集有16个关键点）
- **KeypointMSELoss**: 使用 MSE 损失函数

### 8. 数据集配置
```python
dataset_type = 'MpiiDataset'
data_mode = 'topdown'
data_root = 'data/mpii/'
```
- 使用 MPII 数据集
- 采用 top-down 方式（先检测人，再估计姿态）

### 9. 数据增强管道
```python
train_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='RandomFlip', direction='horizontal'),
    dict(type='RandomBBoxTransform', shift_prob=0),
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='GenerateTarget', encoder=codec),
    dict(type='PackPoseInputs')
]
```
- **RandomFlip**: 随机水平翻转
- **TopdownAffine**: 仿射变换到指定尺寸
- **GenerateTarget**: 生成热图标签

### 10. 评估指标
```python
val_evaluator = dict(type='MpiiPCKAccuracy')
```
- 使用 PCK (Percentage of Correct Keypoints) 准确率作为评估指标
