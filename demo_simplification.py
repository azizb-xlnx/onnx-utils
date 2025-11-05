#!/usr/bin/env python3
"""
Demo script showing ONNX simplification effects.
Run this script to see the before/after comparison.

Usage:
    python demo_simplification.py
"""

import os
import sys
import numpy as np

def check_dependencies():
    """Check if required packages are installed."""
    required_packages = {
        'onnx': 'onnx',
        'onnxruntime': 'onnxruntime', 
        'onnxsim': 'onnxsim'
    }
    
    missing = []
    for package_name, import_name in required_packages.items():
        try:
            __import__(import_name)
            print(f"✓ {package_name} is installed")
        except ImportError:
            missing.append(package_name)
            print(f"✗ {package_name} is missing")
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with: pip install " + " ".join(missing))
        return False
    return True

def find_onnx_models():
    """Find ONNX models in the current directory."""
    models = []
    for file in os.listdir('.'):
        if file.endswith('.onnx'):
            size_mb = os.path.getsize(file) / (1024 * 1024)
            models.append((file, size_mb))
    
    # Sort by size (largest first)
    models.sort(key=lambda x: x[1], reverse=True)
    return models

def demo_with_existing_model():
    """Demo simplification with an existing model."""
    models = find_onnx_models()
    
    if not models:
        print("No ONNX models found in current directory.")
        return
    
    print("Available ONNX models:")
    for i, (name, size) in enumerate(models):
        print(f"  {i+1}. {name} ({size:.2f} MB)")
    
    # Use the largest model for demo
    demo_model = models[0][0]
    print(f"\nUsing model: {demo_model}")
    
    # Import here after dependency check
    import onnx
    import onnxsim
    import onnxruntime as ort
    
    # Load and analyze original
    print("\nAnalyzing original model...")
    original_model = onnx.load(demo_model)
    original_nodes = len(original_model.graph.node)
    original_size = os.path.getsize(demo_model) / (1024 * 1024)
    
    print(f"  Nodes: {original_nodes}")
    print(f"  Size: {original_size:.2f} MB")
    
    # Simplify
    print("\nSimplifying model...")
    simplified_name = f"simplified_{demo_model}"
    
    try:
        simplified_model, check = onnxsim.simplify(original_model)
        
        if check:
            onnx.save(simplified_model, simplified_name)
            
            # Analyze simplified
            simplified_nodes = len(simplified_model.graph.node)
            simplified_size = os.path.getsize(simplified_name) / (1024 * 1024)
            
            print(f"  Simplified nodes: {simplified_nodes}")
            print(f"  Simplified size: {simplified_size:.2f} MB")
            
            # Calculate improvements
            node_reduction = (1 - simplified_nodes / original_nodes) * 100
            size_reduction = (1 - simplified_size / original_size) * 100
            
            print(f"\nImprovements:")
            print(f"  Node reduction: {node_reduction:.1f}%")
            print(f"  Size reduction: {size_reduction:.1f}%")
            
            print(f"\nFiles created:")
            print(f"  Original: {demo_model}")
            print(f"  Simplified: {simplified_name}")
            
        else:
            print("Simplification validation failed!")
            
    except Exception as e:
        print(f"Error during simplification: {e}")

def main():
    print("ONNX Simplification Demo")
    print("=" * 40)
    
    if not check_dependencies():
        print("\nPlease install missing dependencies first:")
        print("pip install onnx onnxruntime onnxsim")
        return
    
    demo_with_existing_model()

if __name__ == "__main__":
    main()