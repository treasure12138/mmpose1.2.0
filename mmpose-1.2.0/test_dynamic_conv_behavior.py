#!/usr/bin/env python3
"""
Test DynamicConv behavior to understand the tensor size mismatch
"""

import torch
import torch.nn as nn
from fightingcv_attention.conv.DynamicConv import DynamicConv

def test_conv_comparison():
    """Compare regular Conv2d vs DynamicConv behavior"""
    
    print("="*60)
    print("COMPARING CONV2D VS DYNAMICCONV BEHAVIOR")
    print("="*60)
    
    # Test input
    input_tensor = torch.randn(1, 64, 128, 128)
    print(f"Input shape: {input_tensor.shape}")
    
    # Regular Conv2d with stride=2
    regular_conv = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False)
    
    # DynamicConv with stride=2
    dynamic_conv = DynamicConv(in_planes=64, out_planes=64, kernel_size=3, stride=2, padding=1, bias=False)
    
    print("\n--- Regular Conv2d ---")
    try:
        with torch.no_grad():
            regular_output = regular_conv(input_tensor)
        print(f"✓ Regular Conv2d output shape: {regular_output.shape}")
    except Exception as e:
        print(f"✗ Regular Conv2d failed: {e}")
    
    print("\n--- DynamicConv ---")
    try:
        with torch.no_grad():
            dynamic_output = dynamic_conv(input_tensor)
        print(f"✓ DynamicConv output shape: {dynamic_output.shape}")
    except Exception as e:
        print(f"✗ DynamicConv failed: {e}")
        print(f"Error type: {type(e).__name__}")
        
        # This might be the issue - DynamicConv might not support stride properly
        if "invalid for input of size" in str(e):
            print("\n" + "="*50)
            print("IDENTIFIED THE ISSUE!")
            print("="*50)
            print("DynamicConv doesn't handle stride=2 properly!")
            print("It's trying to reshape to wrong dimensions.")
            print("Solution: Use regular Conv2d for conv2 instead of DynamicConv")

def test_dynamic_conv_stride_1():
    """Test if DynamicConv works with stride=1"""
    
    print("\n" + "="*60)
    print("TESTING DYNAMICCONV WITH STRIDE=1")
    print("="*60)
    
    # Test input
    input_tensor = torch.randn(1, 64, 128, 128)
    print(f"Input shape: {input_tensor.shape}")
    
    # DynamicConv with stride=1
    dynamic_conv = DynamicConv(in_planes=64, out_planes=64, kernel_size=3, stride=1, padding=1, bias=False)
    
    try:
        with torch.no_grad():
            dynamic_output = dynamic_conv(input_tensor)
        print(f"✓ DynamicConv (stride=1) output shape: {dynamic_output.shape}")
        return True
    except Exception as e:
        print(f"✗ DynamicConv (stride=1) failed: {e}")
        return False

if __name__ == "__main__":
    test_conv_comparison()
    test_dynamic_conv_stride_1()
    
    print("\n" + "="*60)
    print("SOLUTION RECOMMENDATION")
    print("="*60)
    print("Based on the test results:")
    print("1. If DynamicConv fails with stride=2, use regular Conv2d for conv2")
    print("2. Keep DynamicConv only where stride=1 is needed")
    print("3. This will fix the tensor dimension mismatch issue")
