# HRNet 消融实验运行指南

## 快速开始

### 1. 准备环境
确保您已经安装了 MMPose 和相关依赖：
```bash
# 检查环境
python -c "import mmpose; print(mmpose.__version__)"
```

### 2. 准备数据
确保 MPII 数据集已正确配置：
```bash
# 检查数据目录结构
ls data/mpii/
# 应该包含: annotations/ images/
```

### 3. 运行单个消融实验
```bash
# 运行 HRNet-W18 宽度消融实验
python tools/train.py ablation_configs/hrnet_w18_ablation.py \
    --work-dir work_dirs/ablation_w18

# 运行深度消融实验
python tools/train.py ablation_configs/hrnet_shallow_ablation.py \
    --work-dir work_dirs/ablation_shallow
```

### 4. 批量运行所有消融实验
```bash
# 运行所有消融实验
python run_ablation_experiments.py --gpus 1 --base-work-dir work_dirs/ablation_studies
```

### 5. 分析结果
```bash
# 进入结果目录
cd work_dirs/ablation_studies

# 运行分析脚本
python analyze_results.py
```

## 详细实验说明

### 实验1: 网络宽度消融 (HRNet-W18 vs W32)
**目的**: 比较不同网络宽度对性能的影响
**配置文件**: `ablation_configs/hrnet_w18_ablation.py`
**预期结果**: W32 应该比 W18 性能更好，但参数量更大

### 实验2: 网络深度消融
**目的**: 研究模块重复次数的影响
**配置文件**: `ablation_configs/hrnet_shallow_ablation.py`
**预期结果**: 更深的网络通常性能更好，但训练时间更长

### 实验3: 数据增强消融
**目的**: 评估数据增强的重要性
**配置文件**: `ablation_configs/hrnet_no_augmentation_ablation.py`
**预期结果**: 无数据增强的模型性能应该明显下降

### 实验4: 损失函数消融
**目的**: 比较不同损失函数的效果
**配置文件**: `ablation_configs/hrnet_focal_loss_ablation.py`
**预期结果**: Focal Loss 可能在困难样本上表现更好

### 实验5: 输入分辨率消融
**目的**: 研究输入分辨率对性能的影响
**配置文件**: `ablation_configs/hrnet_high_resolution_ablation.py`
**预期结果**: 更高分辨率通常带来更好性能，但计算成本更高

## 实验结果分析

### 性能指标
- **PCK@0.5**: 主要评估指标，表示预测关键点在真实关键点0.5倍头部尺寸范围内的比例
- **训练时间**: 每个epoch的训练时间
- **推理速度**: FPS (帧每秒)
- **模型大小**: 参数量和存储空间

### 预期结果对比表

| 实验 | PCK@0.5 (预期) | 参数量 | 训练时间 | 推理速度 |
|------|----------------|--------|----------|----------|
| HRNet-W32 (基线) | ~90.0% | 28.5M | 基准 | 基准 |
| HRNet-W18 | ~88.5% | 9.6M | 更快 | 更快 |
| 浅层网络 | ~89.0% | 更少 | 更快 | 更快 |
| 无数据增强 | ~87.0% | 28.5M | 基准 | 基准 |
| Focal Loss | ~90.2% | 28.5M | 基准 | 基准 |
| 高分辨率 | ~91.0% | 28.5M | 更慢 | 更慢 |

## 高级消融实验

### 1. 创建自定义消融实验
```python
# 示例：测试不同的学习率
_base_ = ['../configs/body_2d_keypoint/topdown_heatmap/mpii/td-hm_hrnet-w32_8xb64-210e_mpii-256x256.py']

# 修改学习率
optim_wrapper = dict(optimizer=dict(
    type='Adam',
    lr=1e-3,  # 原来是5e-4
))

experiment_name = 'hrnet_high_lr_ablation'
```

### 2. 多分支融合消融
```python
# 测试只使用单个分支
model = dict(
    backbone=dict(
        extra=dict(
            # 只保留stage1和stage2，移除多分支结构
            stage3=dict(num_branches=1, num_channels=(32,)),
            stage4=dict(num_branches=1, num_channels=(32,))
        )
    )
)
```

### 3. 激活函数消融
```python
# 测试不同的激活函数
model = dict(
    backbone=dict(
        extra=dict(
            # 在每个stage中添加不同的激活函数配置
            activation='swish'  # 或 'gelu', 'mish' 等
        )
    )
)
```

## 实验最佳实践

### 1. 实验设计原则
- **控制变量**: 每次只改变一个因素
- **重复实验**: 每个配置至少运行3次
- **记录详细**: 保存所有配置和结果
- **统计分析**: 计算均值和标准差

### 2. 资源管理
```bash
# 监控GPU使用情况
nvidia-smi

# 设置合适的batch size
# 高分辨率实验可能需要减少batch size
# 浅层网络可以增加batch size
```

### 3. 结果验证
```bash
# 验证模型性能
python tools/test.py config_file checkpoint_file --eval PCK

# 可视化结果
python demo/image_demo.py \
    demo/resources/sunglasses.jpg \
    config_file \
    checkpoint_file \
    --out-file result.jpg
```

## 故障排除

### 常见问题
1. **内存不足**: 减少batch size或输入分辨率
2. **收敛困难**: 调整学习率或增加warm-up
3. **性能下降**: 检查数据预处理和增强策略

### 调试技巧
```bash
# 使用小数据集快速测试
python tools/train.py config_file --work-dir debug_dir --cfg-options train_dataloader.dataset.ann_file=debug_annotations.json

# 启用详细日志
python tools/train.py config_file --work-dir work_dir --cfg-options log_level=DEBUG
```

## 总结

通过系统性的消融实验，您可以：
1. 理解HRNet各组件的重要性
2. 找到性能-效率的最佳平衡点
3. 为特定应用场景优化模型
4. 验证设计选择的合理性

记住，消融实验的目标是获得对模型的深入理解，而不仅仅是追求最高性能。
