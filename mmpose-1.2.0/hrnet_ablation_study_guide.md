# HRNet 消融实验指导

## 消融实验概述
消融实验是通过系统性地移除或修改模型的某些组件来研究各个组件对模型性能的贡献。对于 HRNet，我们可以从以下几个维度进行消融实验：

## 1. 网络宽度消融实验

### 实验目的
研究不同网络宽度对性能的影响

### 实验设计
- **HRNet-W18**: 基础通道数为 18
- **HRNet-W32**: 基础通道数为 32（原始配置）
- **HRNet-W48**: 基础通道数为 48

### 配置修改要点
```python
# HRNet-W18 配置
stage2=dict(num_channels=(18, 36))
stage3=dict(num_channels=(18, 36, 72))
stage4=dict(num_channels=(18, 36, 72, 144))

# HRNet-W48 配置  
stage2=dict(num_channels=(48, 96))
stage3=dict(num_channels=(48, 96, 192))
stage4=dict(num_channels=(48, 96, 192, 384))
```

## 2. 网络深度消融实验

### 实验目的
研究不同阶段模块重复次数对性能的影响

### 实验设计
- **减少 Stage3 模块数**: 从 4 减少到 2 或 1
- **减少 Stage4 模块数**: 从 3 减少到 1
- **增加模块数**: 测试更深的网络

### 配置修改示例
```python
# 减少模块数的配置
stage3=dict(num_modules=2)  # 原来是 4
stage4=dict(num_modules=1)  # 原来是 3
```

## 3. 多分辨率融合消融实验

### 实验目的
研究多分辨率特征融合的重要性

### 实验设计
- **单分支网络**: 只保留最高分辨率分支
- **双分支网络**: 只保留前两个分支
- **无融合网络**: 移除分支间的信息交换

## 4. 损失函数消融实验

### 实验目的
比较不同损失函数的效果

### 实验设计
- **MSE Loss** (原始)
- **Focal Loss**
- **Wing Loss**
- **AdaptiveWing Loss**

### 配置修改示例
```python
# Focal Loss
loss=dict(type='FocalLoss', use_target_weight=True, alpha=2, gamma=2)

# Wing Loss
loss=dict(type='WingLoss', use_target_weight=True, omega=10, epsilon=2)
```

## 5. 数据增强消融实验

### 实验目的
研究不同数据增强策略的影响

### 实验设计
- **无数据增强**: 移除所有增强
- **仅翻转**: 只保留水平翻转
- **添加旋转**: 增加旋转增强
- **添加缩放**: 增加缩放增强

### 配置修改示例
```python
# 无数据增强
train_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    # 移除 RandomFlip
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='GenerateTarget', encoder=codec),
    dict(type='PackPoseInputs')
]

# 添加旋转增强
train_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='RandomFlip', direction='horizontal'),
    dict(type='RandomBBoxTransform', 
         shift_prob=0.3, 
         rotate_prob=0.6, 
         rotate_factor=40),  # 添加旋转
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='GenerateTarget', encoder=codec),
    dict(type='PackPoseInputs')
]
```

## 6. 输入分辨率消融实验

### 实验目的
研究输入图像分辨率对性能的影响

### 实验设计
- **128×128**: 低分辨率
- **256×256**: 原始分辨率
- **384×384**: 高分辨率

### 配置修改示例
```python
# 384×384 分辨率配置
codec = dict(
    type='MSRAHeatmap', 
    input_size=(384, 384), 
    heatmap_size=(96, 96),  # 相应调整热图尺寸
    sigma=3  # 可能需要调整 sigma
)
```

## 7. 预训练权重消融实验

### 实验目的
研究预训练权重的重要性

### 实验设计
- **ImageNet 预训练** (原始)
- **随机初始化**
- **其他数据集预训练**

### 配置修改示例
```python
# 随机初始化
init_cfg=dict(type='Normal', layer='Conv2d', std=0.001)

# 或者移除 init_cfg
# init_cfg=None
```

## 实验执行建议

### 1. 实验设计原则
- **控制变量**: 每次只改变一个因素
- **多次运行**: 每个配置运行多次取平均值
- **统计显著性**: 使用适当的统计测试

### 2. 评估指标
- **PCK@0.5**: 主要评估指标
- **PCK@0.1**: 更严格的评估
- **AUC**: 曲线下面积
- **推理速度**: FPS 或推理时间
- **模型大小**: 参数量和存储空间

### 3. 实验记录
建议记录以下信息：
- 配置文件名称
- 修改的具体参数
- 训练时间和收敛情况
- 最终性能指标
- 模型大小和推理速度

### 4. 结果分析
- 绘制性能对比图表
- 分析性能-效率权衡
- 识别关键组件
- 总结最佳配置
