#!/usr/bin/env python3
"""
Debug script to identify the tensor size mismatch in HRNetDSC
"""

import torch
import torch.nn as nn
from mmpose.models.backbones.hrnet_dsc import HRNetDSC

def test_hrnet_dsc():
    """Test HRNetDSC with the same configuration as the failing case"""
    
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
    model = HRNetDSC(extra=extra, in_channels=3)
    model.eval()
    
    # Test with input size from config (256x256)
    input_tensor = torch.randn(1, 3, 256, 256)
    
    print("Testing HRNetDSC forward pass...")
    print(f"Input shape: {input_tensor.shape}")
    
    try:
        with torch.no_grad():
            output = model(input_tensor)
        print("✓ Forward pass successful!")
        print(f"Output shapes: {[o.shape for o in output]}")
        return True
    except Exception as e:
        print(f"✗ Forward pass failed with error: {e}")
        print(f"Error type: {type(e).__name__}")
        return False

def analyze_tensor_dimensions():
    """Analyze the expected tensor dimensions at each stage"""
    
    print("\n" + "="*50)
    print("TENSOR DIMENSION ANALYSIS")
    print("="*50)
    
    # Input: 256x256
    print("Input: (B, 3, 256, 256)")
    
    # After conv1 (stride=2): 128x128
    print("After conv1 (stride=2): (B, 64, 128, 128)")
    
    # After conv2 (stride=2): 64x64  
    print("After conv2 (stride=2): (B, 64, 64, 64)")
    
    # After stage1 (BOTTLENECK, expansion=4): 64x64
    print("After stage1: (B, 256, 64, 64)")
    
    # After DSC1: should maintain same size
    print("After DSC1: (B, 256, 64, 64)")
    
    # Stage2 branches: 64x64 and 32x32
    print("Stage2 branch 0: (B, 32, 64, 64)")
    print("Stage2 branch 1: (B, 64, 32, 32)")
    
    print("\nPOTENTIAL ISSUE:")
    print("The error 'size of tensor a (128) must match size of tensor b (64)' suggests")
    print("there's a mismatch in spatial dimensions (128 vs 64 pixels)")
    print("This could be in the DSC modules or transition layers.")

if __name__ == "__main__":
    analyze_tensor_dimensions()
    success = test_hrnet_dsc()
    
    if not success:
        print("\n" + "="*50)
        print("DEBUGGING SUGGESTIONS")
        print("="*50)
        print("1. Check DepthwiseSeparableConvolution stride parameter")
        print("2. Verify transition layer dimensions")
        print("3. Check if DSC modules preserve spatial dimensions")
        print("4. Compare with original HRNet tensor flow")
