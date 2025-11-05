#!/usr/bin/env python3
"""
Test script to compare ONNX models before and after simplification.

This script:
1. Creates a PyTorch model and exports it to ONNX
2. Simplifies the ONNX model using onnxsim
3. Runs both models with ONNXRuntime and compares outputs
4. Shows performance metrics and file size differences

Requirements:
    pip install torch onnx onnxruntime onnxsim numpy
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
import onnxsim
from pathlib import Path


class ComplexTestModel(nn.Module):
    """A complex model to demonstrate the benefits of ONNX simplification."""
    
    def __init__(self, input_dim=128, hidden_dim=256, output_dim=64):
        super().__init__()
        
        # Multiple parallel branches with redundant operations
        self.branch1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        self.branch2 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh()
        )
        
        # Attention mechanism with redundant operations
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim // 2,
            num_heads=8,
            batch_first=True
        )
        
        # Final layers with some redundant computations
        self.final = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid()
        )
        
        # Additional layers that create computation redundancy
        self.redundant_transform = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.Identity(),  # This should be optimized away
            nn.ReLU(),
            nn.Linear(output_dim, output_dim)
        )
        
    def forward(self, x):
        # Branch processing
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        
        # Attention on combined features
        combined = torch.cat([b1, b2], dim=-1)
        combined = combined.unsqueeze(1)  # Add sequence dimension
        attn_out, _ = self.attention(combined, combined, combined)
        attn_out = attn_out.squeeze(1)  # Remove sequence dimension
        
        # Final processing
        out = self.final(attn_out)
        
        # Add some redundant operations that could be simplified
        out = out + 0.0  # This should be optimized away
        out = out * 1.0  # This should be optimized away
        out = self.redundant_transform(out)
        
        return out


def export_pytorch_model(model, dummy_input, output_path, dynamic_axes=None):
    """Export PyTorch model to ONNX format."""
    print(f"Exporting PyTorch model to {output_path}...")
    
    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=dynamic_axes or {
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
    print(f"✓ Model exported to {output_path}")


def simplify_onnx_model(input_path, output_path):
    """Simplify ONNX model using onnxsim."""
    print(f"Simplifying ONNX model: {input_path} -> {output_path}...")
    
    try:
        # Load the model
        model = onnx.load(input_path)
        
        # Simplify the model
        simplified_model, check = onnxsim.simplify(
            model,
            check_n=3,  # Check with 3 different inputs
            perform_optimization=True,
            fuse_bn=True
        )
        
        if check:
            onnx.save(simplified_model, output_path)
            print(f"✓ Simplified model saved to {output_path}")
            return True
        else:
            print("✗ Model simplification validation failed!")
            return False
            
    except Exception as e:
        print(f"✗ Error during simplification: {e}")
        return False


def analyze_model_info(model_path):
    """Analyze ONNX model and return information."""
    model = onnx.load(model_path)
    
    # Get file size
    file_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
    
    # Count nodes
    num_nodes = len(model.graph.node)
    
    # Count parameters
    num_params = sum(
        np.prod(init.dims) for init in model.graph.initializer
    )
    
    # Get unique operator types
    op_types = set(node.op_type for node in model.graph.node)
    
    return {
        'file_size_mb': file_size,
        'num_nodes': num_nodes,
        'num_params': num_params,
        'num_op_types': len(op_types),
        'op_types': sorted(op_types)
    }


def create_onnx_session(model_path, providers=None):
    """Create ONNXRuntime inference session."""
    if providers is None:
        providers = ['CPUExecutionProvider']
    
    try:
        session = ort.InferenceSession(model_path, providers=providers)
        return session
    except Exception as e:
        print(f"Error creating ONNX session for {model_path}: {e}")
        return None


def benchmark_model(session, input_data, num_runs=100, warmup_runs=10):
    """Benchmark ONNX model inference time."""
    input_name = session.get_inputs()[0].name
    
    # Warmup runs
    for _ in range(warmup_runs):
        session.run(None, {input_name: input_data})
    
    # Benchmark runs
    start_time = time.time()
    for _ in range(num_runs):
        output = session.run(None, {input_name: input_data})
    end_time = time.time()
    
    avg_time_ms = (end_time - start_time) / num_runs * 1000
    return avg_time_ms, output[0]


def compare_outputs(output1, output2, tolerance=1e-5):
    """Compare two model outputs."""
    if output1.shape != output2.shape:
        return False, f"Shape mismatch: {output1.shape} vs {output2.shape}"
    
    abs_diff = np.abs(output1 - output2)
    max_diff = np.max(abs_diff)
    mean_diff = np.mean(abs_diff)
    
    is_close = np.allclose(output1, output2, atol=tolerance, rtol=tolerance)
    
    return is_close, {
        'max_absolute_diff': max_diff,
        'mean_absolute_diff': mean_diff,
        'relative_error': max_diff / (np.max(np.abs(output1)) + 1e-8)
    }


def print_comparison_table(original_info, simplified_info, original_time, simplified_time):
    """Print a comparison table of model statistics."""
    print("\n" + "="*80)
    print("                         MODEL COMPARISON")
    print("="*80)
    print(f"{'Metric':<30} {'Original':<20} {'Simplified':<20} {'Improvement':<10}")
    print("-"*80)
    
    # File size
    size_reduction = (1 - simplified_info['file_size_mb'] / original_info['file_size_mb']) * 100
    print(f"{'File Size (MB)':<30} {original_info['file_size_mb']:<20.2f} "
          f"{simplified_info['file_size_mb']:<20.2f} {size_reduction:<10.1f}%")
    
    # Number of nodes
    node_reduction = (1 - simplified_info['num_nodes'] / original_info['num_nodes']) * 100
    print(f"{'Number of Nodes':<30} {original_info['num_nodes']:<20} "
          f"{simplified_info['num_nodes']:<20} {node_reduction:<10.1f}%")
    
    # Number of operator types
    op_reduction = (1 - simplified_info['num_op_types'] / original_info['num_op_types']) * 100
    print(f"{'Operator Types':<30} {original_info['num_op_types']:<20} "
          f"{simplified_info['num_op_types']:<20} {op_reduction:<10.1f}%")
    
    # Inference time
    time_improvement = (1 - simplified_time / original_time) * 100
    print(f"{'Inference Time (ms)':<30} {original_time:<20.2f} "
          f"{simplified_time:<20.2f} {time_improvement:<10.1f}%")
    
    print("-"*80)


def main():
    """Main function to test ONNX simplification."""
    print("ONNX Simplification Test")
    print("=" * 50)
    
    # Configuration
    batch_size = 4
    input_dim = 128
    model_name = "complex_test_model"
    
    # Create output directory
    output_dir = Path("onnx_simplification_test")
    output_dir.mkdir(exist_ok=True)
    
    # File paths
    original_onnx = output_dir / f"{model_name}_original.onnx"
    simplified_onnx = output_dir / f"{model_name}_simplified.onnx"
    
    # 1. Create PyTorch model
    print("\n1. Creating PyTorch model...")
    model = ComplexTestModel(input_dim=input_dim)
    dummy_input = torch.randn(batch_size, input_dim)
    
    # Test PyTorch model
    model.eval()
    with torch.no_grad():
        pytorch_output = model(dummy_input).numpy()
    print(f"✓ PyTorch model created, output shape: {pytorch_output.shape}")
    
    # 2. Export to ONNX
    print("\n2. Exporting to ONNX...")
    export_pytorch_model(model, dummy_input, str(original_onnx))
    
    # 3. Simplify ONNX model
    print("\n3. Simplifying ONNX model...")
    simplification_success = simplify_onnx_model(str(original_onnx), str(simplified_onnx))
    
    if not simplification_success:
        print("Simplification failed. Exiting.")
        return
    
    # 4. Analyze both models
    print("\n4. Analyzing models...")
    original_info = analyze_model_info(str(original_onnx))
    simplified_info = analyze_model_info(str(simplified_onnx))
    
    # 5. Create ONNX Runtime sessions
    print("\n5. Creating ONNXRuntime sessions...")
    original_session = create_onnx_session(str(original_onnx))
    simplified_session = create_onnx_session(str(simplified_onnx))
    
    if original_session is None or simplified_session is None:
        print("Failed to create ONNX sessions. Exiting.")
        return
    
    # 6. Test inference and compare outputs
    print("\n6. Testing inference and comparing outputs...")
    numpy_input = dummy_input.numpy()
    
    # Run inference on both models
    original_time, original_output = benchmark_model(original_session, numpy_input)
    simplified_time, simplified_output = benchmark_model(simplified_session, numpy_input)
    
    # Compare outputs
    outputs_match, diff_stats = compare_outputs(original_output, simplified_output)
    
    print(f"✓ Original model inference time: {original_time:.2f} ms")
    print(f"✓ Simplified model inference time: {simplified_time:.2f} ms")
    
    if outputs_match:
        print("✓ Model outputs match within tolerance!")
    else:
        print("✗ Model outputs differ!")
        print(f"  Max absolute difference: {diff_stats['max_absolute_diff']:.2e}")
        print(f"  Mean absolute difference: {diff_stats['mean_absolute_diff']:.2e}")
        print(f"  Relative error: {diff_stats['relative_error']:.2e}")
    
    # 7. Compare with PyTorch output
    print("\n7. Comparing with PyTorch output...")
    pytorch_vs_original, _ = compare_outputs(pytorch_output, original_output)
    pytorch_vs_simplified, _ = compare_outputs(pytorch_output, simplified_output)
    
    print(f"✓ PyTorch vs Original ONNX: {'Match' if pytorch_vs_original else 'Differ'}")
    print(f"✓ PyTorch vs Simplified ONNX: {'Match' if pytorch_vs_simplified else 'Differ'}")
    
    # 8. Print comprehensive comparison
    print_comparison_table(original_info, simplified_info, original_time, simplified_time)
    
    # 9. Test with different batch sizes (if dynamic axes work)
    print("\n8. Testing with different batch sizes...")
    for test_batch_size in [1, 8, 16]:
        test_input = np.random.randn(test_batch_size, input_dim).astype(np.float32)
        
        try:
            _, orig_out = benchmark_model(original_session, test_input, num_runs=10)
            _, simp_out = benchmark_model(simplified_session, test_input, num_runs=10)
            
            batch_match, _ = compare_outputs(orig_out, simp_out)
            print(f"✓ Batch size {test_batch_size}: {'Match' if batch_match else 'Differ'}")
            
        except Exception as e:
            print(f"✗ Error with batch size {test_batch_size}: {e}")
    
    # 10. Summary
    print("\n" + "="*80)
    print("                              SUMMARY")
    print("="*80)
    size_reduction = (1 - simplified_info['file_size_mb'] / original_info['file_size_mb']) * 100
    node_reduction = (1 - simplified_info['num_nodes'] / original_info['num_nodes']) * 100
    time_improvement = (1 - simplified_time / original_time) * 100
    
    print(f"Model size reduction: {size_reduction:.1f}%")
    print(f"Node count reduction: {node_reduction:.1f}%")
    print(f"Inference time improvement: {time_improvement:.1f}%")
    print(f"Output accuracy: {'Preserved' if outputs_match else 'Changed'}")
    
    print(f"\nFiles saved to: {output_dir.absolute()}")
    print(f"- Original model: {original_onnx.name}")
    print(f"- Simplified model: {simplified_onnx.name}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTest interrupted by user.")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()