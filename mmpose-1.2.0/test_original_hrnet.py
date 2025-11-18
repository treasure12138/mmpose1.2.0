#!/usr/bin/env python3
"""
Test the original HRNet with DynamicConv to see if it causes the tensor mismatch
"""

import torch
import torch.nn as nn

def test_dynamic_conv_issue():
    """Test if the issue is in the original HRNet's DynamicConv usage"""
    
    print("="*50)
    print("TESTING ORIGINAL HRNET WITH DYNAMICCONV")
    print("="*50)
    
    try:
        from mmpose.models.backbones.hrnet import HRNet
        
        # Configuration from the failing case
        extra = dict(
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
        
        # Create model
        model = HRNet(extra=extra, in_channels=3)
        model.eval()
        
        # Test with input size from config (256x256)
        input_tensor = torch.randn(1, 3, 256, 256)
        
        print("Testing original HRNet forward pass...")
        print(f"Input shape: {input_tensor.shape}")
        
        with torch.no_grad():
            output = model(input_tensor)
        print("✓ Forward pass successful!")
        print(f"Output shapes: {[o.shape for o in output]}")
        return True
        
    except Exception as e:
        print(f"✗ Forward pass failed with error: {e}")
        print(f"Error type: {type(e).__name__}")
        
        # Check if it's the DynamicConv issue
        if "size of tensor a" in str(e) and "must match the size of tensor b" in str(e):
            print("\n" + "="*50)
            print("IDENTIFIED THE ISSUE!")
            print("="*50)
            print("The error is in the original HRNet's DynamicConv usage!")
            print("In hrnet.py line ~350, DynamicConv is used incorrectly:")
            print("  self.conv2 = DynamicConv(in_planes=64, out_planes=64, ...)")
            print("But DynamicConv expects different parameters than regular Conv2d")
            print("\nThe issue is likely:")
            print("1. DynamicConv stride parameter is not set correctly")
            print("2. DynamicConv expects stride=1 but the original conv2 needs stride=2")
        
        return False

def analyze_dynamic_conv_parameters():
    """Analyze what parameters DynamicConv expects"""
    
    print("\n" + "="*50)
    print("DYNAMICCONV PARAMETER ANALYSIS")
    print("="*50)
    
    try:
        from fightingcv_attention.conv.DynamicConv import DynamicConv
        
        print("DynamicConv class found!")
        print("Checking constructor parameters...")
        
        # Try to create a DynamicConv to see what parameters it expects
        try:
            # This is how it's used in hrnet.py
            conv = DynamicConv(in_planes=64, out_planes=64, kernel_size=3, stride=1, padding=1, bias=False)
            print("✓ DynamicConv creation successful with stride=1")
            
            # Test with stride=2 (what the original conv2 needs)
            conv2 = DynamicConv(in_planes=64, out_planes=64, kernel_size=3, stride=2, padding=1, bias=False)
            print("✓ DynamicConv creation successful with stride=2")
            
        except Exception as e:
            print(f"✗ DynamicConv creation failed: {e}")
            
    except ImportError as e:
        print(f"✗ Cannot import DynamicConv: {e}")

if __name__ == "__main__":
    analyze_dynamic_conv_parameters()
    test_dynamic_conv_issue()
