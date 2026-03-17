#!/usr/bin/env python3
"""
Debug script to check what move_base is missing.
Run this AFTER Docker is up to diagnose issues.
"""

import roslibpy
import time
import json

def main():
    print("=" * 70)
    print("MOVE_BASE DIAGNOSTIC")
    print("=" * 70)
    
    ros = roslibpy.Ros(host='localhost', port=9090)
    
    try:
        ros.run()
        print("✅ Connected to rosbridge")
    except Exception as e:
        print(f"❌ Cannot connect to rosbridge: {e}")
        return
    
    time.sleep(1)
    
    # 1. Check what topics exist
    print("\n" + "=" * 70)
    print("1. AVAILABLE TOPICS")
    print("=" * 70)
    
    topics = ros.get_topics()
    
    # Key topics to check
    key_topics = [
        '/tf',
        '/tf_static',
        '/move_base/status',
        '/move_base/goal',
        '/move_base/result',
        '/move_base/feedback',
        '/move_base_simple/goal',
        '/cmd_vel',
        '/depth_points',
        '/semantic_costmap',
        '/move_base/global_costmap/costmap',
        '/move_base/local_costmap/costmap',
        '/move_base/NavfnROS/plan',
        '/move_base/DWAPlannerROS/local_plan',
    ]
    
    for topic in key_topics:
        if topic in topics:
            print(f"  ✅ {topic}")
        else:
            print(f"  ❌ {topic} - MISSING!")
    
    # 2. Check what services exist
    print("\n" + "=" * 70)
    print("2. MOVE_BASE SERVICES")
    print("=" * 70)
    
    services = ros.get_services()
    
    key_services = [
        '/move_base/make_plan',
        '/move_base/clear_costmaps',
        '/move_base/get_loggers',
    ]
    
    for service in key_services:
        if service in services:
            print(f"  ✅ {service}")
        else:
            print(f"  ❌ {service} - MISSING!")
    
    # 3. Check TF tree
    print("\n" + "=" * 70)
    print("3. TF FRAMES")
    print("=" * 70)
    
    # Subscribe to /tf and collect frames
    tf_frames = set()
    tf_received = [False]
    
    def on_tf(msg):
        tf_received[0] = True
        for transform in msg.get('transforms', []):
            parent = transform.get('header', {}).get('frame_id', '')
            child = transform.get('child_frame_id', '')
            if parent:
                tf_frames.add(parent)
            if child:
                tf_frames.add(child)
    
    tf_sub = roslibpy.Topic(ros, '/tf', 'tf2_msgs/TFMessage')
    tf_sub.subscribe(on_tf)
    
    time.sleep(2)  # Collect TF for 2 seconds
    tf_sub.unsubscribe()
    
    if tf_received[0]:
        print(f"  ✅ TF is being published")
        print(f"  Frames: {sorted(tf_frames)}")
        
        required_frames = ['odom', 'base_link']
        for frame in required_frames:
            if frame in tf_frames:
                print(f"    ✅ {frame}")
            else:
                print(f"    ❌ {frame} - MISSING!")
    else:
        print(f"  ❌ NO TF MESSAGES RECEIVED!")
    
    # 4. Check move_base status
    print("\n" + "=" * 70)
    print("4. MOVE_BASE STATUS")
    print("=" * 70)
    
    status_received = [None]
    
    def on_status(msg):
        status_received[0] = msg
    
    status_sub = roslibpy.Topic(ros, '/move_base/status', 'actionlib_msgs/GoalStatusArray')
    status_sub.subscribe(on_status)
    
    time.sleep(2)
    status_sub.unsubscribe()
    
    if status_received[0]:
        status_list = status_received[0].get('status_list', [])
        if status_list:
            for s in status_list:
                print(f"  Goal ID: {s.get('goal_id', {}).get('id', 'N/A')}")
                print(f"  Status: {s.get('status', 'N/A')}")
                print(f"  Text: {s.get('text', 'N/A')}")
        else:
            print("  ℹ️  Status published but no active goals")
    else:
        print("  ❌ NO STATUS RECEIVED - move_base may be stuck!")
    
    # 5. Check semantic_costmap
    print("\n" + "=" * 70)
    print("5. SEMANTIC COSTMAP")
    print("=" * 70)
    
    costmap_received = [None]
    
    def on_costmap(msg):
        costmap_received[0] = msg
    
    costmap_sub = roslibpy.Topic(ros, '/semantic_costmap', 'nav_msgs/OccupancyGrid')
    costmap_sub.subscribe(on_costmap)
    
    time.sleep(2)
    costmap_sub.unsubscribe()
    
    if costmap_received[0]:
        info = costmap_received[0].get('info', {})
        print(f"  ✅ Semantic costmap received")
        print(f"     Size: {info.get('width')}x{info.get('height')}")
        print(f"     Resolution: {info.get('resolution')}m")
        print(f"     Frame: {costmap_received[0].get('header', {}).get('frame_id')}")
    else:
        print("  ❌ NO SEMANTIC COSTMAP RECEIVED!")
        print("     This may cause StaticLayer to block!")
    
    # 6. Check for rosout errors
    print("\n" + "=" * 70)
    print("6. ROSOUT (errors/warnings)")
    print("=" * 70)
    
    rosout_msgs = []
    
    def on_rosout(msg):
        level = msg.get('level', 0)
        if level >= 8:  # WARN or higher
            rosout_msgs.append(msg)
    
    if '/rosout' in topics:
        rosout_sub = roslibpy.Topic(ros, '/rosout', 'rosgraph_msgs/Log')
        rosout_sub.subscribe(on_rosout)
        
        time.sleep(3)
        rosout_sub.unsubscribe()
        
        if rosout_msgs:
            for msg in rosout_msgs[-10:]:  # Last 10 messages
                level_names = {1: 'DEBUG', 2: 'INFO', 4: 'WARN', 8: 'ERROR', 16: 'FATAL'}
                level = level_names.get(msg.get('level', 0), 'UNKNOWN')
                name = msg.get('name', 'unknown')
                text = msg.get('msg', '')
                print(f"  [{level}] {name}: {text[:80]}")
        else:
            print("  ℹ️  No warnings/errors captured")
    else:
        print("  ❌ /rosout topic not available")
    
    # 7. Try to call move_base service
    print("\n" + "=" * 70)
    print("7. MOVE_BASE CLEAR_COSTMAPS SERVICE")
    print("=" * 70)
    
    if '/move_base/clear_costmaps' in services:
        try:
            service = roslibpy.Service(ros, '/move_base/clear_costmaps', 'std_srvs/Empty')
            result = service.call(roslibpy.ServiceRequest())
            print("  ✅ clear_costmaps service responded - move_base is alive!")
        except Exception as e:
            print(f"  ❌ Service call failed: {e}")
    else:
        print("  ❌ Service not available - move_base may not be fully initialized")
    
    print("\n" + "=" * 70)
    print("DIAGNOSIS COMPLETE")
    print("=" * 70)
    
    ros.terminate()


if __name__ == "__main__":
    main()
