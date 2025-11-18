#!/usr/bin/env python3
"""
HRNet 消融实验运行脚本
使用此脚本可以批量运行多个消融实验
"""

import os
import subprocess
import argparse
from pathlib import Path

def run_experiment(config_path, work_dir, gpus=1):
    """运行单个实验"""
    cmd = [
        'python', 'tools/train.py',
        config_path,
        '--work-dir', work_dir,
        '--gpus', str(gpus)
    ]
    
    print(f"Running experiment: {config_path}")
    print(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"Experiment completed successfully: {config_path}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Experiment failed: {config_path}")
        print(f"Error: {e.stderr}")
        return False

def main():
    parser = argparse.ArgumentParser(description='Run HRNet ablation experiments')
    parser.add_argument('--gpus', type=int, default=1, help='Number of GPUs to use')
    parser.add_argument('--base-work-dir', type=str, default='work_dirs/ablation_studies', 
                       help='Base directory for experiment outputs')
    
    args = parser.parse_args()
    
    # 定义消融实验配置
    experiments = [
        {
            'name': 'hrnet_w18_width',
            'config': 'ablation_configs/hrnet_w18_ablation.py',
            'description': 'HRNet-W18 width ablation study'
        },
        {
            'name': 'hrnet_shallow_depth',
            'config': 'ablation_configs/hrnet_shallow_ablation.py',
            'description': 'HRNet shallow network depth ablation study'
        },
        {
            'name': 'hrnet_no_augmentation',
            'config': 'ablation_configs/hrnet_no_augmentation_ablation.py',
            'description': 'HRNet without data augmentation ablation study'
        },
        {
            'name': 'hrnet_focal_loss',
            'config': 'ablation_configs/hrnet_focal_loss_ablation.py',
            'description': 'HRNet with Focal Loss ablation study'
        },
        {
            'name': 'hrnet_high_resolution',
            'config': 'ablation_configs/hrnet_high_resolution_ablation.py',
            'description': 'HRNet high resolution input ablation study'
        }
    ]
    
    # 创建基础工作目录
    base_work_dir = Path(args.base_work_dir)
    base_work_dir.mkdir(parents=True, exist_ok=True)
    
    # 运行实验
    results = {}
    for exp in experiments:
        print(f"\n{'='*60}")
        print(f"Starting experiment: {exp['name']}")
        print(f"Description: {exp['description']}")
        print(f"{'='*60}")
        
        work_dir = base_work_dir / exp['name']
        success = run_experiment(exp['config'], str(work_dir), args.gpus)
        results[exp['name']] = success
    
    # 打印结果摘要
    print(f"\n{'='*60}")
    print("EXPERIMENT RESULTS SUMMARY")
    print(f"{'='*60}")
    
    for exp_name, success in results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"{exp_name:<30} {status}")
    
    # 生成结果分析脚本
    analysis_script = base_work_dir / "analyze_results.py"
    with open(analysis_script, 'w') as f:
        f.write("""#!/usr/bin/env python3
import json
import matplotlib.pyplot as plt
from pathlib import Path

def analyze_results():
    \"\"\"分析消融实验结果\"\"\"
    base_dir = Path(__file__).parent
    
    results = {}
    for exp_dir in base_dir.iterdir():
        if exp_dir.is_dir() and exp_dir.name != '__pycache__':
            log_file = exp_dir / 'vis_data' / 'scalars.json'
            if log_file.exists():
                with open(log_file, 'r') as f:
                    data = json.load(f)
                    # 提取最终PCK值
                    if 'val/mpii/PCK' in data:
                        final_pck = max(data['val/mpii/PCK'])
                        results[exp_dir.name] = final_pck
    
    # 绘制结果对比图
    if results:
        plt.figure(figsize=(12, 6))
        names = list(results.keys())
        values = list(results.values())
        
        plt.bar(names, values)
        plt.title('HRNet Ablation Study Results')
        plt.xlabel('Experiment')
        plt.ylabel('PCK Accuracy')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(base_dir / 'ablation_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 打印结果表格
        print("\\nAblation Study Results:")
        print("-" * 50)
        for name, pck in sorted(results.items(), key=lambda x: x[1], reverse=True):
            print(f"{name:<30} PCK: {pck:.3f}")

if __name__ == '__main__':
    analyze_results()
""")
    
    print(f"\nAnalysis script generated: {analysis_script}")
    print("Run 'python analyze_results.py' in the work directory to analyze results.")

if __name__ == '__main__':
    main()
