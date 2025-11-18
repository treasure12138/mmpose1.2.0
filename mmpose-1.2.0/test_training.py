#!/usr/bin/env python3
"""
Test training with the fixed HRNet configurations to verify the tensor mismatch is resolved
"""

import torch
import torch.nn as nn
from mmengine.config import Config
from mmpose.models import build_pose_estimator

def test_model_training(config_path, model_name):
    """Test model forward pass and basic training step"""
    
    print(f"\n{'='*60}")
    print(f"TESTING {model_name}")
    print(f"Config: {config_path}")
    print(f"{'='*60}")
    
    try:
        # Load config
        cfg = Config.fromfile(config_path)
        
        # Build model
        model = build_pose_estimator(cfg.model)
        model.eval()
        
        # Create dummy input data
        batch_size = 2
        input_tensor = torch.randn(batch_size, 3, 256, 256)
        
        # Create dummy target data (for training test)
        dummy_data_sample = []
        for i in range(batch_size):
            # Create a simple data sample structure
            sample = type('DataSample', (), {})()
            sample.gt_heatmaps = torch.randn(16, 64, 64)  # 16 keypoints, 64x64 heatmap
            sample.heatmap_mask = torch.ones(16, 64, 64)
            dummy_data_sample.append(sample)
        
        print(f"Input shape: {input_tensor.shape}")
        
        # Test forward pass
        print("Testing forward pass...")
        with torch.no_grad():
            outputs = model(input_tensor, dummy_data_sample, mode='predict')
        
        print("✓ Forward pass successful!")
        print(f"Output type: {type(outputs)}")
        
        # Test training mode
        print("Testing training mode...")
        model.train()
        
        # Test loss computation
        try:
            loss_dict = model(input_tensor, dummy_data_sample, mode='loss')
            print("✓ Training mode successful!")
            print(f"Loss keys: {list(loss_dict.keys()) if isinstance(loss_dict, dict) else 'Not a dict'}")
            return True
            
        except Exception as e:
            print(f"✗ Training mode failed: {e}")
            return False
            
    except Exception as e:
        print(f"✗ Model test failed: {e}")
        print(f"Error type: {type(e).__name__}")
        return False

def main():
    """Test both original HRNet and HRNetDSC configurations"""
    
    print("TESTING HRNET CONFIGURATIONS FOR TENSOR MISMATCH ISSUES")
    print("="*80)
    
    # Test original HRNet configuration
    original_config = "configs/body_2d_keypoint/topdown_heatmap/mpii/td-hm_hrnet-w32_8xb64-210e_mpii-256x256.py"
    success1 = test_model_training(original_config, "Original HRNet")
    
    # Test HRNetDSC configuration
    dsc_config = "configs/body_2d_keypoint/topdown_heatmap/mpii/td_hm_hrnet-DSC-w32_8x64-210e_mpii-256x256.py"
    success2 = test_model_training(dsc_config, "HRNetDSC")
    
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Original HRNet: {'✓ PASSED' if success1 else '✗ FAILED'}")
    print(f"HRNetDSC: {'✓ PASSED' if success2 else '✗ FAILED'}")
    
    if success1 and success2:
        print("\n🎉 All tests passed! The tensor mismatch issue has been resolved.")
        print("You can now run your ablation experiments with both configurations.")
    else:
        print("\n⚠️  Some tests failed. Please check the error messages above.")
    
    return success1 and success2

if __name__ == "__main__":
    main()
