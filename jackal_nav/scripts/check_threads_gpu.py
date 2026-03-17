#!/usr/bin/env python3
"""
Diagnostic script to check for thread leaks and GPU status.

Run this alongside the navigation server to monitor:
- Active thread count
- GPU memory usage
- CUDA utilization

Usage:
    python3 check_threads_gpu.py
"""

import os
import sys
import time
import threading
import psutil

def get_thread_count():
    """Get number of active threads in current process"""
    return threading.active_count()

def get_thread_names():
    """Get names of all active threads"""
    return [t.name for t in threading.enumerate()]

def get_gpu_info():
    """Get GPU memory info using nvidia-smi"""
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu', 
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            parts = result.stdout.strip().split(', ')
            return {
                'memory_used_mb': int(parts[0]),
                'memory_total_mb': int(parts[1]),
                'gpu_util_percent': int(parts[2])
            }
    except Exception as e:
        pass
    return None

def get_cuda_info():
    """Get CUDA memory info using PyTorch"""
    try:
        import torch
        if torch.cuda.is_available():
            return {
                'allocated_gb': torch.cuda.memory_allocated() / 1e9,
                'reserved_gb': torch.cuda.memory_reserved() / 1e9,
                'max_allocated_gb': torch.cuda.max_memory_allocated() / 1e9,
            }
    except:
        pass
    return None

def get_process_info():
    """Get current process info"""
    process = psutil.Process()
    return {
        'cpu_percent': process.cpu_percent(),
        'memory_mb': process.memory_info().rss / 1e6,
        'num_threads': process.num_threads(),
        'open_files': len(process.open_files()),
    }

def monitor_loop(interval=2.0):
    """Continuously monitor and print status"""
    print("=" * 70)
    print("THREAD & GPU MONITOR")
    print("=" * 70)
    print("Press Ctrl+C to stop\n")
    
    initial_threads = get_thread_count()
    max_threads = initial_threads
    
    while True:
        try:
            # Thread info
            thread_count = get_thread_count()
            thread_names = get_thread_names()
            max_threads = max(max_threads, thread_count)
            
            # GPU info
            gpu_info = get_gpu_info()
            cuda_info = get_cuda_info()
            
            # Process info
            proc_info = get_process_info()
            
            # Print report
            print(f"\n{'='*70}")
            print(f"[{time.strftime('%H:%M:%S')}] STATUS REPORT")
            print(f"{'='*70}")
            
            # Threads
            print(f"\n📊 THREADS:")
            print(f"   Active: {thread_count} (initial: {initial_threads}, max: {max_threads})")
            if thread_count > initial_threads + 5:
                print(f"   ⚠️  WARNING: Thread count increased significantly!")
            
            # Show thread names (collapsed if too many)
            if len(thread_names) <= 10:
                for name in thread_names:
                    print(f"      - {name}")
            else:
                print(f"      {thread_names[:5]} ... and {len(thread_names)-5} more")
            
            # GPU
            print(f"\n🎮 GPU:")
            if gpu_info:
                used_pct = 100 * gpu_info['memory_used_mb'] / gpu_info['memory_total_mb']
                print(f"   Memory: {gpu_info['memory_used_mb']}MB / {gpu_info['memory_total_mb']}MB ({used_pct:.1f}%)")
                print(f"   Utilization: {gpu_info['gpu_util_percent']}%")
            else:
                print("   nvidia-smi not available")
            
            if cuda_info:
                print(f"   PyTorch Allocated: {cuda_info['allocated_gb']:.2f}GB")
                print(f"   PyTorch Reserved: {cuda_info['reserved_gb']:.2f}GB")
                print(f"   PyTorch Max Allocated: {cuda_info['max_allocated_gb']:.2f}GB")
            
            # Process
            print(f"\n💻 PROCESS:")
            print(f"   CPU: {proc_info['cpu_percent']:.1f}%")
            print(f"   Memory: {proc_info['memory_mb']:.1f}MB")
            print(f"   OS Threads: {proc_info['num_threads']}")
            print(f"   Open Files: {proc_info['open_files']}")
            
            # Warnings
            if thread_count > 50:
                print(f"\n🔴 CRITICAL: Too many threads ({thread_count})!")
            if gpu_info and gpu_info['memory_used_mb'] > 0.9 * gpu_info['memory_total_mb']:
                print(f"\n🔴 CRITICAL: GPU memory almost full!")
            
            time.sleep(interval)
            
        except KeyboardInterrupt:
            print("\n\nMonitoring stopped.")
            break


def check_sam3_timing():
    """Check SAM3 timing breakdown"""
    print("\n" + "=" * 70)
    print("SAM3 TIMING TEST")
    print("=" * 70)
    
    try:
        import torch
        import numpy as np
        from PIL import Image
        import cv2
        
        # Check CUDA
        print(f"\nCUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA device: {torch.cuda.get_device_name()}")
            print(f"CUDA memory: {torch.cuda.memory_allocated()/1e9:.2f}GB allocated")
        
        # Try to import SAM3
        sam3_path = os.path.expanduser("~/Desktop/Google_API_Navigation/Codebase/sam3")
        sys.path.insert(0, sam3_path)
        
        from sam3 import get_sam3
        
        config_path = os.path.expanduser(
            "~/Desktop/Google_API_Navigation/Codebase/sam3/sam3.yaml"
        )
        
        print(f"\nLoading SAM3 from: {config_path}")
        
        # Time model loading
        t0 = time.time()
        sam3 = get_sam3(config_path, use_repo=True)
        load_time = time.time() - t0
        print(f"Model load time: {load_time:.2f}s")
        
        # Create dummy image
        dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        pil_image = Image.fromarray(dummy_image)
        
        # Warm-up run
        print("\nWarm-up run...")
        t0 = time.time()
        _ = sam3.segment(pil_image)
        warmup_time = time.time() - t0
        print(f"Warm-up time: {warmup_time:.2f}s")
        
        # Timed runs
        print("\nTimed runs (3 iterations):")
        times = []
        for i in range(3):
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
            t0 = time.time()
            _ = sam3.segment(pil_image)
            elapsed = time.time() - t0
            times.append(elapsed)
            print(f"  Run {i+1}: {elapsed:.2f}s")
        
        avg_time = sum(times) / len(times)
        print(f"\nAverage time: {avg_time:.2f}s")
        
        if avg_time > 1.5:
            print("\n⚠️  SAM3 is slower than expected!")
            print("   On RTX 5070 Ti, expect < 1.0s per frame")
            print("\n   Possible causes:")
            print("   - CUDA not being used (check torch.cuda.is_available())")
            print("   - Model not on GPU")
            print("   - Thread contention from other processes")
        else:
            print("\n✅ SAM3 timing looks good!")
            
    except Exception as e:
        print(f"\n❌ SAM3 test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--monitor", action="store_true", help="Run continuous monitoring")
    parser.add_argument("--sam3", action="store_true", help="Test SAM3 timing")
    parser.add_argument("--interval", type=float, default=2.0, help="Monitor interval in seconds")
    
    args = parser.parse_args()
    
    if args.sam3:
        check_sam3_timing()
    elif args.monitor:
        monitor_loop(args.interval)
    else:
        # Default: show current status once
        print("\n📊 Current Thread Count:", get_thread_count())
        print("   Thread Names:", get_thread_names())
        
        gpu_info = get_gpu_info()
        if gpu_info:
            print(f"\n🎮 GPU Memory: {gpu_info['memory_used_mb']}MB / {gpu_info['memory_total_mb']}MB")
        
        print("\nRun with --monitor for continuous monitoring")
        print("Run with --sam3 to test SAM3 timing")
