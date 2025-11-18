#!/usr/bin/env python3
"""
Test script to verify HRNet with DynamicConv integration fix.
This script tests the channel dimension compatibility.
"""

import torch
import torch.nn as nn
import sys
import os

# Add the current directory to Python path
sys.path.insert(0, os.getcwd())

def test_hrnet_dynamic_conv():
    """Test HRNet with DynamicConv to ensure channel dimensions are correct."""
    
    print("Testing HRNet with DynamicConv integration...")
    
    try:
        # Import the fixed HRNet
        from mmpose.models.backbones.hrnet import HRNet
        
        # Define HRNet configuration (same as in the config file)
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
                num_channels=(32, 64, 128, 256)))
        
        # Create HRNet model with 3 input channels (RGB)
        model = HRNet(extra=extra, in_channels=3)
        model.eval()
        
        print("✓ HRNet model created successfully")
        
        # Create test input tensor (batch_size=2, channels=3, height=256, width=256)
        test_input = torch.randn(2, 3, 256, 256)
        print(f"✓ Test input created with shape: {test_input.shape}")
        
        # Test forward pass
        with torch.no_grad():
            outputs = model(test_input)
        
        print("✓ Forward pass completed successfully!")
        print(f"✓ Number of output branches: {len(outputs)}")
        
        # Print output shapes
        for i, output in enumerate(outputs):
            print(f"  Branch {i+1} output shape: {output.shape}")
        
        # Verify expected output shapes for HRNet-W32
        expected_channels = [32, 64, 128, 256]
        expected_spatial_size = 64  # 256/4 = 64 for the highest resolution branch
        
        for i, (output, expected_ch) in enumerate(zip(outputs, expected_channels)):
            batch_size, channels, height, width = output.shape
            expected_h = expected_spatial_size // (2**i)
            expected_w = expected_spatial_size // (2**i)
            
            assert channels == expected_ch, f"Branch {i+1}: Expected {expected_ch} channels, got {channels}"
            assert height == expected_h, f"Branch {i+1}: Expected height {expected_h}, got {height}"
            assert width == expected_w, f"Branch {i+1}: Expected width {expected_w}, got {width}"
            
            print(f"✓ Branch {i+1} output shape verification passed")
        
        print("\n🎉 All tests passed! HRNet with DynamicConv is working correctly.")
        print("✓ Channel dimensions are properly aligned")
        print("✓ DynamicConv integration is successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_dynamic_conv_parameters():
    """Test that DynamicConv parameters are correctly configured."""
    
    print("\nTesting DynamicConv parameter configuration...")
    
    try:
        from mmpose.models.backbones.hrnet import HRNet
        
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
                num_modules=1,  # Reduced for faster testing
                num_branches=3,
                block='BASIC',
                num_blocks=(4, 4, 4),
                num_channels=(32, 64, 128)),
            stage4=dict(
                num_modules=1,  # Reduced for faster testing
                num_branches=4,
                block='BASIC',
                num_blocks=(4, 4, 4, 4),
                num_channels=(32, 64, 128, 256)))
        
        model = HRNet(extra=extra, in_channels=3)
        
        # Check conv1 parameters
        conv1 = model.conv1
        print(f"✓ conv1 - in_planes: {conv1.in_planes}, out_planes: {conv1.out_planes}")
        assert conv1.in_planes == 3, f"conv1 should have 3 input planes, got {conv1.in_planes}"
        assert conv1.out_planes == 64, f"conv1 should have 64 output planes, got {conv1.out_planes}"
        
        # Check conv2 parameters
        conv2 = model.conv2
        print(f"✓ conv2 - in_planes: {conv2.in_planes}, out_planes: {conv2.out_planes}")
        assert conv2.in_planes == 64, f"conv2 should have 64 input planes, got {conv2.in_planes}"
        assert conv2.out_planes == 64, f"conv2 should have 64 output planes, got {conv2.out_planes}"
        
        print("✓ DynamicConv parameters are correctly configured!")
        return True
        
    except Exception as e:
        print(f"❌ DynamicConv parameter test failed: {str(e)}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("HRNet DynamicConv Integration Test")
    print("=" * 60)
    
    # Test 1: Basic functionality
    test1_passed = test_hrnet_dynamic_conv()
    
    # Test 2: Parameter configuration
    test2_passed = test_dynamic_conv_parameters()
    
    print("\n" + "=" * 60)
    print("Test Summary:")
    print(f"✓ Basic functionality test: {'PASSED' if test1_passed else 'FAILED'}")
    print(f"✓ Parameter configuration test: {'PASSED' if test2_passed else 'FAILED'}")
    
    if test1_passed and test2_passed:
        print("\n🎉 All tests passed! The DynamicConv integration fix is successful.")
        print("You can now proceed with your ablation experiments.")
    else:
        print("\n❌ Some tests failed. Please check the error messages above.")
        sys.exit(1)
