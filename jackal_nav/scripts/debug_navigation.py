#!/usr/bin/env python3
"""
Quick Debug Script for Move_Base Navigation
============================================

Tests:
1. SAM3 segmentation output
2. TF publishing to ROS
3. LaserScan publishing

Run this to debug individual components.
"""

import os
import sys
import time
import cv2
import numpy as np

# Path setup
DEPTH_ANYTHING_PATH = os.path.expanduser("~/Desktop/Google_API_Navigation/Codebase/Depth-Anything-V2/metric_depth")
SAM3_PATH = os.path.expanduser("~/Desktop/Google_API_Navigation/Codebase/sam3")
sys.path.insert(0, DEPTH_ANYTHING_PATH)
sys.path.insert(0, SAM3_PATH)

def test_sam3(image_path, config_path):
    """Test SAM3 segmentation on a single image"""
    print("\n" + "="*60)
    print("TESTING SAM3 SEGMENTATION")
    print("="*60)
    
    import yaml
    from sam3 import get_sam3, SAMKeys
    from PIL import Image
    
    # Load config
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    
    queries = cfg.get('queries', [])
    color_map = np.array(cfg.get('color_map', [])).reshape(-1, 3)
    
    print(f"Queries: {queries}")
    print(f"Color map shape: {color_map.shape}")
    print(f"Colors:")
    for i, (q, c) in enumerate(zip(queries, color_map)):
        print(f"  {i}: {q} -> RGB({c[0]}, {c[1]}, {c[2]})")
    
    # Load image
    image = cv2.imread(image_path)
    print(f"\nImage shape: {image.shape}")
    
    # Initialize SAM3
    print("\nInitializing SAM3...")
    sam3 = get_sam3(config_path, use_repo=True)
    print("SAM3 initialized!")
    
    # Run segmentation
    print("\nRunning segmentation...")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    
    start = time.time()
    results = sam3.segment(pil_image)
    elapsed = time.time() - start
    print(f"Segmentation completed in {elapsed:.2f}s")
    
    # Analyze results
    labels = results.get(SAMKeys.labels, [])
    masks = results.get(SAMKeys.masks, [])
    
    print(f"\nResults:")
    print(f"  Number of detections: {len(labels)}")
    
    h, w = image.shape[:2]
    
    # Create class map
    class_map = np.full((h, w), 4, dtype=np.uint8)  # 4 = OBSTACLE
    
    # Create visualization (same as SAM3 raw output)
    raw_vis = np.full((h, w, 3), 128, dtype=np.uint8)  # Gray = undetected
    
    for idx in range(len(labels)):
        label_idx = labels[idx]
        mask = np.array(masks[idx])
        
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask.astype(np.float32), (w, h)) > 0.5
        else:
            mask = mask > 0.5
        
        query_name = queries[label_idx] if label_idx < len(queries) else "unknown"
        color = color_map[label_idx] if label_idx < len(color_map) else [128, 128, 128]
        pixel_count = np.sum(mask)
        
        print(f"  Detection {idx}: query='{query_name}' (idx={label_idx}), "
              f"color=RGB({color[0]},{color[1]},{color[2]}), pixels={pixel_count}")
        
        # Color to class
        r, g, b = color
        if r > 240 and g > 240 and b > 240:
            semantic_class = 0  # SIDEWALK
            class_name = "SIDEWALK"
        elif r < 50 and g < 50 and b > 200:
            semantic_class = 1  # ROAD
            class_name = "ROAD"
        elif r < 50 and g > 200 and b < 50:
            semantic_class = 2  # CROSSWALK
            class_name = "CROSSWALK"
        elif r < 30 and g < 30 and b < 30:
            semantic_class = 3  # CURB
            class_name = "CURB"
        else:
            semantic_class = 4  # OBSTACLE
            class_name = "OBSTACLE"
        
        print(f"    -> Mapped to: {class_name} (class={semantic_class})")
        
        class_map[mask] = semantic_class
        raw_vis[mask] = [color[2], color[1], color[0]]  # RGB to BGR
    
    # Count classes
    print(f"\nClass counts in final map:")
    for cls in range(5):
        count = np.sum(class_map == cls)
        names = ["SIDEWALK", "ROAD", "CROSSWALK", "CURB", "OBSTACLE"]
        print(f"  {names[cls]}: {count} pixels")
    
    # Create visualization
    vis_colors = {
        0: (0, 255, 0),      # SIDEWALK = Green
        1: (255, 0, 0),      # ROAD = Blue
        2: (0, 255, 255),    # CROSSWALK = Yellow
        3: (0, 165, 255),    # CURB = Orange
        4: (0, 0, 255),      # OBSTACLE = Red
    }
    
    class_vis = np.zeros((h, w, 3), dtype=np.uint8)
    for cls, color in vis_colors.items():
        class_vis[class_map == cls] = color
    
    # Save outputs
    output_dir = os.path.dirname(image_path)
    cv2.imwrite(os.path.join(output_dir, "debug_raw_sam3.jpg"), raw_vis)
    cv2.imwrite(os.path.join(output_dir, "debug_class_map.jpg"), class_vis)
    
    # Show side by side
    combined = np.hstack([image, raw_vis, class_vis])
    cv2.imwrite(os.path.join(output_dir, "debug_combined.jpg"), combined)
    
    print(f"\nSaved debug images to {output_dir}/")
    print("  debug_raw_sam3.jpg - Raw SAM3 colors")
    print("  debug_class_map.jpg - Mapped to semantic classes")
    print("  debug_combined.jpg - Side by side comparison")
    
    # Display
    cv2.imshow("Original | Raw SAM3 | Class Map", cv2.resize(combined, (1920, 480)))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return class_map


def test_ros_tf():
    """Test TF publishing to ROS"""
    print("\n" + "="*60)
    print("TESTING ROS TF PUBLISHING")
    print("="*60)
    
    import roslibpy
    
    # Connect to rosbridge
    print("Connecting to rosbridge at localhost:9090...")
    ros = roslibpy.Ros(host='localhost', port=9090)
    ros.run()
    
    if not ros.is_connected:
        print("ERROR: Could not connect to rosbridge!")
        return False
    
    print("Connected!")
    
    # Create TF publisher
    tf_pub = roslibpy.Topic(ros, '/tf', 'tf2_msgs/TFMessage')
    tf_pub.advertise()
    print("Advertised /tf topic")
    
    # Publish some transforms
    print("\nPublishing TF transforms...")
    for i in range(50):
        now = time.time()
        secs = int(now)
        nsecs = int((now - secs) * 1e9)
        
        tf_msg = {
            'transforms': [{
                'header': {
                    'seq': i,
                    'stamp': {'secs': secs, 'nsecs': nsecs},
                    'frame_id': 'odom'
                },
                'child_frame_id': 'base_link',
                'transform': {
                    'translation': {'x': 0.0, 'y': 0.0, 'z': 0.0},
                    'rotation': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0}
                }
            }]
        }
        
        tf_pub.publish(roslibpy.Message(tf_msg))
        
        if i % 10 == 0:
            print(f"  Published TF {i}, timestamp: {secs}.{nsecs}")
        
        time.sleep(0.1)
    
    print("\nDone publishing TF!")
    print("Check Docker logs for move_base - warnings should stop")
    
    tf_pub.unadvertise()
    ros.terminate()
    
    return True


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Debug navigation components")
    parser.add_argument("--test", choices=["sam3", "tf", "all"], default="all",
                       help="Which test to run")
    parser.add_argument("--image", type=str, 
                       default="./nav_sessions/movebase_*/images/frame_000001.jpg",
                       help="Image path for SAM3 test")
    parser.add_argument("--sam3-config", type=str,
                       default=os.path.expanduser("~/Desktop/Google_API_Navigation/Codebase/sam3/sam3.yaml"),
                       help="SAM3 config path")
    
    args = parser.parse_args()
    
    # Find image if glob pattern
    if "*" in args.image:
        import glob
        matches = glob.glob(args.image)
        if matches:
            args.image = sorted(matches)[-1]
            print(f"Using image: {args.image}")
        else:
            print(f"No images found matching: {args.image}")
            args.image = None
    
    if args.test in ["sam3", "all"] and args.image and os.path.exists(args.image):
        test_sam3(args.image, args.sam3_config)
    
    if args.test in ["tf", "all"]:
        test_ros_tf()


if __name__ == "__main__":
    main()
