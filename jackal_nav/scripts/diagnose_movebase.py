#!/usr/bin/env python3
"""
Move_Base Comprehensive Diagnostic Tool
========================================

This script checks EVERY component of the navigation stack:
1. ROS Core connectivity
2. rosbridge connectivity
3. TF tree (odom → base_link)
4. Topics being published
5. move_base status
6. Global costmap
7. Local costmap
8. DWA planner status
9. cmd_vel output
10. Goal reception

Run this while the navigation server is running to diagnose issues.

Usage:
    python3 diagnose_movebase.py
    python3 diagnose_movebase.py --continuous  # Keep monitoring
    python3 diagnose_movebase.py --publish-test-tf  # Publish test TF

Author: Claude (Anthropic)
"""

import time
import json
import argparse
import threading
from datetime import datetime

try:
    import roslibpy
    ROS_AVAILABLE = True
except ImportError:
    print("ERROR: roslibpy not installed. Run: pip install roslibpy")
    ROS_AVAILABLE = False
    exit(1)


class MoveBaseDiagnostic:
    def __init__(self, host='localhost', port=9090):
        self.host = host
        self.port = port
        self.ros = None
        
        # Data storage
        self.tf_data = {}
        self.cmd_vel_data = []
        self.move_base_status = None
        self.global_costmap_info = None
        self.local_costmap_info = None
        self.current_goal = None
        self.odom_data = None
        self.pointcloud_data = None
        
        # Subscribers
        self.subscribers = []
        
        # Timestamps
        self.last_tf_time = 0
        self.last_cmd_vel_time = 0
        self.last_costmap_time = 0
        self.last_pointcloud_time = 0
    
    def connect(self):
        """Connect to rosbridge"""
        print(f"\n{'='*60}")
        print("CONNECTING TO ROSBRIDGE")
        print(f"{'='*60}")
        
        try:
            self.ros = roslibpy.Ros(host=self.host, port=self.port)
            self.ros.run()
            
            if self.ros.is_connected:
                print(f"✅ Connected to rosbridge at {self.host}:{self.port}")
                return True
            else:
                print(f"❌ Failed to connect to rosbridge at {self.host}:{self.port}")
                return False
        except Exception as e:
            print(f"❌ Connection error: {e}")
            return False
    
    def disconnect(self):
        """Disconnect from rosbridge"""
        for sub in self.subscribers:
            try:
                sub.unsubscribe()
            except:
                pass
        
        if self.ros:
            self.ros.terminate()
    
    def setup_subscribers(self):
        """Setup all diagnostic subscribers"""
        print(f"\n{'='*60}")
        print("SETTING UP SUBSCRIBERS")
        print(f"{'='*60}")
        
        # TF
        tf_sub = roslibpy.Topic(self.ros, '/tf', 'tf2_msgs/TFMessage')
        tf_sub.subscribe(self._on_tf)
        self.subscribers.append(tf_sub)
        print("  ✅ Subscribed to /tf")
        
        # cmd_vel (from move_base)
        cmd_vel_sub = roslibpy.Topic(self.ros, '/cmd_vel', 'geometry_msgs/Twist')
        cmd_vel_sub.subscribe(self._on_cmd_vel)
        self.subscribers.append(cmd_vel_sub)
        print("  ✅ Subscribed to /cmd_vel")
        
        # move_base status
        status_sub = roslibpy.Topic(self.ros, '/move_base/status', 'actionlib_msgs/GoalStatusArray')
        status_sub.subscribe(self._on_status)
        self.subscribers.append(status_sub)
        print("  ✅ Subscribed to /move_base/status")
        
        # move_base result
        result_sub = roslibpy.Topic(self.ros, '/move_base/result', 'move_base_msgs/MoveBaseActionResult')
        result_sub.subscribe(self._on_result)
        self.subscribers.append(result_sub)
        print("  ✅ Subscribed to /move_base/result")
        
        # Global costmap
        global_costmap_sub = roslibpy.Topic(self.ros, '/move_base/global_costmap/costmap', 'nav_msgs/OccupancyGrid')
        global_costmap_sub.subscribe(self._on_global_costmap)
        self.subscribers.append(global_costmap_sub)
        print("  ✅ Subscribed to /move_base/global_costmap/costmap")
        
        # Local costmap
        local_costmap_sub = roslibpy.Topic(self.ros, '/move_base/local_costmap/costmap', 'nav_msgs/OccupancyGrid')
        local_costmap_sub.subscribe(self._on_local_costmap)
        self.subscribers.append(local_costmap_sub)
        print("  ✅ Subscribed to /move_base/local_costmap/costmap")
        
        # Current goal
        goal_sub = roslibpy.Topic(self.ros, '/move_base/current_goal', 'geometry_msgs/PoseStamped')
        goal_sub.subscribe(self._on_goal)
        self.subscribers.append(goal_sub)
        print("  ✅ Subscribed to /move_base/current_goal")
        
        # PointCloud2 (depth_points)
        pointcloud_sub = roslibpy.Topic(self.ros, '/depth_points', 'sensor_msgs/PointCloud2')
        pointcloud_sub.subscribe(self._on_pointcloud)
        self.subscribers.append(pointcloud_sub)
        print("  ✅ Subscribed to /depth_points")
        
        # Semantic costmap (from our server)
        semantic_sub = roslibpy.Topic(self.ros, '/semantic_costmap', 'nav_msgs/OccupancyGrid')
        semantic_sub.subscribe(self._on_semantic_costmap)
        self.subscribers.append(semantic_sub)
        print("  ✅ Subscribed to /semantic_costmap")
        
        # DWA local plan
        local_plan_sub = roslibpy.Topic(self.ros, '/move_base/DWAPlannerROS/local_plan', 'nav_msgs/Path')
        local_plan_sub.subscribe(self._on_local_plan)
        self.subscribers.append(local_plan_sub)
        print("  ✅ Subscribed to /move_base/DWAPlannerROS/local_plan")
        
        # Global plan
        global_plan_sub = roslibpy.Topic(self.ros, '/move_base/NavfnROS/plan', 'nav_msgs/Path')
        global_plan_sub.subscribe(self._on_global_plan)
        self.subscribers.append(global_plan_sub)
        print("  ✅ Subscribed to /move_base/NavfnROS/plan")
    
    # Callback handlers
    def _on_tf(self, msg):
        self.last_tf_time = time.time()
        for transform in msg.get('transforms', []):
            parent = transform['header']['frame_id']
            child = transform['child_frame_id']
            key = f"{parent} → {child}"
            
            stamp = transform['header']['stamp']
            stamp_sec = stamp['secs'] + stamp['nsecs'] / 1e9
            
            trans = transform['transform']['translation']
            rot = transform['transform']['rotation']
            
            self.tf_data[key] = {
                'stamp': stamp_sec,
                'translation': (trans['x'], trans['y'], trans['z']),
                'rotation': (rot['x'], rot['y'], rot['z'], rot['w']),
                'received_at': time.time()
            }
    
    def _on_cmd_vel(self, msg):
        self.last_cmd_vel_time = time.time()
        linear = msg['linear']
        angular = msg['angular']
        self.cmd_vel_data.append({
            'time': time.time(),
            'linear_x': linear['x'],
            'angular_z': angular['z']
        })
        # Keep only last 100
        if len(self.cmd_vel_data) > 100:
            self.cmd_vel_data = self.cmd_vel_data[-100:]
    
    def _on_status(self, msg):
        status_list = msg.get('status_list', [])
        if status_list:
            self.move_base_status = status_list[-1]
    
    def _on_result(self, msg):
        print(f"  📬 move_base result: {msg.get('status', {}).get('text', 'unknown')}")
    
    def _on_global_costmap(self, msg):
        self.last_costmap_time = time.time()
        info = msg.get('info', {})
        data = msg.get('data', [])
        self.global_costmap_info = {
            'width': info.get('width', 0),
            'height': info.get('height', 0),
            'resolution': info.get('resolution', 0),
            'origin': info.get('origin', {}),
            'data_len': len(data),
            'received_at': time.time()
        }
    
    def _on_local_costmap(self, msg):
        info = msg.get('info', {})
        data = msg.get('data', [])
        self.local_costmap_info = {
            'width': info.get('width', 0),
            'height': info.get('height', 0),
            'resolution': info.get('resolution', 0),
            'origin': info.get('origin', {}),
            'data_len': len(data),
            'received_at': time.time()
        }
    
    def _on_goal(self, msg):
        pose = msg.get('pose', {}).get('position', {})
        self.current_goal = {
            'x': pose.get('x', 0),
            'y': pose.get('y', 0),
            'received_at': time.time()
        }
    
    def _on_pointcloud(self, msg):
        self.last_pointcloud_time = time.time()
        width = msg.get('width', 0)
        height = msg.get('height', 1)
        num_points = width * height
        self.pointcloud_data = {
            'num_points': num_points,
            'width': width,
            'height': height,
            'received_at': time.time()
        }
    
    def _on_semantic_costmap(self, msg):
        info = msg.get('info', {})
        data = msg.get('data', [])
        print(f"  📥 Received semantic_costmap: {info.get('width')}x{info.get('height')}, {len(data)} cells")
    
    def _on_local_plan(self, msg):
        poses = msg.get('poses', [])
        if poses:
            print(f"  📍 DWA local plan: {len(poses)} poses")
    
    def _on_global_plan(self, msg):
        poses = msg.get('poses', [])
        if poses:
            print(f"  🗺️ Global plan: {len(poses)} poses")
    
    def check_topics(self):
        """Check which topics are being published"""
        print(f"\n{'='*60}")
        print("CHECKING TOPIC PUBLICATION STATUS")
        print(f"{'='*60}")
        
        topics_to_check = [
            '/tf',
            '/cmd_vel',
            '/depth_points',
            '/semantic_costmap',
            '/move_base/status',
            '/move_base/global_costmap/costmap',
            '/move_base/local_costmap/costmap',
            '/move_base/current_goal',
            '/move_base_simple/goal',
            '/move_base/DWAPlannerROS/local_plan',
            '/move_base/NavfnROS/plan',
        ]
        
        # Get list of topics
        try:
            topics_service = roslibpy.Service(self.ros, '/rosapi/topics', 'rosapi/Topics')
            result = topics_service.call(roslibpy.ServiceRequest())
            published_topics = result.get('topics', [])
            
            print("\nPublished topics relevant to navigation:")
            for topic in topics_to_check:
                if topic in published_topics:
                    print(f"  ✅ {topic}")
                else:
                    print(f"  ❌ {topic} (NOT PUBLISHED)")
            
            # Check for move_base related topics
            print("\nAll move_base related topics:")
            mb_topics = [t for t in published_topics if 'move_base' in t]
            for t in sorted(mb_topics):
                print(f"  📌 {t}")
                
        except Exception as e:
            print(f"  ⚠️ Could not get topic list: {e}")
    
    def check_services(self):
        """Check move_base services"""
        print(f"\n{'='*60}")
        print("CHECKING MOVE_BASE SERVICES")
        print(f"{'='*60}")
        
        services_to_check = [
            '/move_base/make_plan',
            '/move_base/clear_costmaps',
            '/move_base/get_loggers',
        ]
        
        try:
            services_service = roslibpy.Service(self.ros, '/rosapi/services', 'rosapi/Services')
            result = services_service.call(roslibpy.ServiceRequest())
            available_services = result.get('services', [])
            
            for service in services_to_check:
                if service in available_services:
                    print(f"  ✅ {service}")
                else:
                    print(f"  ❌ {service} (NOT AVAILABLE)")
            
            # Check for move_base services
            print("\nAll move_base services:")
            mb_services = [s for s in available_services if 'move_base' in s]
            for s in sorted(mb_services):
                print(f"  🔧 {s}")
                
        except Exception as e:
            print(f"  ⚠️ Could not get service list: {e}")
    
    def check_params(self):
        """Check move_base parameters"""
        print(f"\n{'='*60}")
        print("CHECKING MOVE_BASE PARAMETERS")
        print(f"{'='*60}")
        
        params_to_check = [
            '/move_base/base_local_planner',
            '/move_base/base_global_planner',
            '/move_base/controller_frequency',
            '/move_base/planner_frequency',
            '/move_base/global_costmap/global_frame',
            '/move_base/global_costmap/robot_base_frame',
            '/move_base/global_costmap/transform_tolerance',
            '/move_base/local_costmap/global_frame',
            '/move_base/local_costmap/transform_tolerance',
            '/move_base/DWAPlannerROS/max_vel_x',
            '/move_base/DWAPlannerROS/max_vel_theta',
        ]
        
        for param in params_to_check:
            try:
                param_service = roslibpy.Service(self.ros, '/rosapi/get_param', 'rosapi/GetParam')
                result = param_service.call(roslibpy.ServiceRequest({'name': param}))
                value = result.get('value', 'N/A')
                # Parse JSON value
                try:
                    value = json.loads(value)
                except:
                    pass
                print(f"  {param}: {value}")
            except Exception as e:
                print(f"  {param}: ❌ Error getting param")
    
    def print_diagnostic_report(self):
        """Print comprehensive diagnostic report"""
        now = time.time()
        
        print(f"\n{'='*60}")
        print(f"DIAGNOSTIC REPORT - {datetime.now().strftime('%H:%M:%S')}")
        print(f"{'='*60}")
        
        # TF Status
        print("\n📐 TF TRANSFORMS:")
        if self.tf_data:
            for key, data in self.tf_data.items():
                age = now - data['received_at']
                stamp_age = now - data['stamp']
                trans = data['translation']
                status = "✅" if age < 1.0 else "⚠️" if age < 5.0 else "❌"
                print(f"  {status} {key}")
                print(f"      Position: ({trans[0]:.3f}, {trans[1]:.3f}, {trans[2]:.3f})")
                print(f"      Last received: {age:.2f}s ago")
                print(f"      Stamp age: {stamp_age:.2f}s")
        else:
            print("  ❌ NO TF DATA RECEIVED!")
        
        # cmd_vel Status
        print("\n🚗 CMD_VEL:")
        if self.cmd_vel_data:
            recent = [d for d in self.cmd_vel_data if now - d['time'] < 5.0]
            if recent:
                latest = recent[-1]
                print(f"  ✅ Receiving cmd_vel")
                print(f"      Latest: linear={latest['linear_x']:.3f}, angular={latest['angular_z']:.3f}")
                print(f"      Messages in last 5s: {len(recent)}")
                
                # Check if all zeros
                non_zero = [d for d in recent if d['linear_x'] != 0 or d['angular_z'] != 0]
                if not non_zero:
                    print(f"      ⚠️ All velocities are ZERO!")
            else:
                print(f"  ⚠️ No cmd_vel in last 5 seconds")
        else:
            print("  ❌ NO CMD_VEL RECEIVED!")
        
        # move_base Status
        print("\n🎯 MOVE_BASE STATUS:")
        if self.move_base_status:
            status_codes = {
                0: "PENDING",
                1: "ACTIVE",
                2: "PREEMPTED",
                3: "SUCCEEDED",
                4: "ABORTED",
                5: "REJECTED",
                6: "PREEMPTING",
                7: "RECALLING",
                8: "RECALLED",
                9: "LOST"
            }
            status_code = self.move_base_status.get('status', -1)
            status_text = status_codes.get(status_code, f"UNKNOWN({status_code})")
            print(f"  Status: {status_text}")
            print(f"  Text: {self.move_base_status.get('text', 'N/A')}")
        else:
            print("  ❌ NO STATUS RECEIVED (move_base may not be running)")
        
        # Costmap Status
        print("\n🗺️ COSTMAPS:")
        if self.global_costmap_info:
            age = now - self.global_costmap_info['received_at']
            print(f"  Global Costmap: ✅")
            print(f"      Size: {self.global_costmap_info['width']}x{self.global_costmap_info['height']}")
            print(f"      Resolution: {self.global_costmap_info['resolution']}m")
            print(f"      Last update: {age:.2f}s ago")
        else:
            print("  Global Costmap: ❌ NOT RECEIVED")
        
        if self.local_costmap_info:
            age = now - self.local_costmap_info['received_at']
            print(f"  Local Costmap: ✅")
            print(f"      Size: {self.local_costmap_info['width']}x{self.local_costmap_info['height']}")
            print(f"      Resolution: {self.local_costmap_info['resolution']}m")
            print(f"      Last update: {age:.2f}s ago")
        else:
            print("  Local Costmap: ❌ NOT RECEIVED")
        
        # PointCloud2 Status
        print("\n📡 POINTCLOUD2 (/depth_points):")
        if self.pointcloud_data:
            age = now - self.pointcloud_data['received_at']
            print(f"  ✅ Receiving PointCloud2")
            print(f"      Number of points: {self.pointcloud_data['num_points']}")
            print(f"      Last update: {age:.2f}s ago")
        else:
            print("  ❌ NO POINTCLOUD2 RECEIVED!")
        
        # Goal Status
        print("\n🎯 CURRENT GOAL:")
        if self.current_goal:
            age = now - self.current_goal['received_at']
            print(f"  ✅ Goal: ({self.current_goal['x']:.2f}, {self.current_goal['y']:.2f})")
            print(f"      Received: {age:.2f}s ago")
        else:
            print("  ❌ NO GOAL SET")
        
        # Summary
        print(f"\n{'='*60}")
        print("SUMMARY:")
        print(f"{'='*60}")
        
        issues = []
        
        if not self.tf_data:
            issues.append("❌ No TF transforms - move_base can't localize robot")
        elif 'odom → base_link' not in self.tf_data:
            issues.append("❌ Missing odom → base_link transform")
        else:
            tf_age = now - self.tf_data.get('odom → base_link', {}).get('received_at', 0)
            if tf_age > 1.0:
                issues.append(f"⚠️ TF is stale ({tf_age:.1f}s old)")
        
        if not self.move_base_status:
            issues.append("❌ move_base not responding - may not be running")
        
        if not self.global_costmap_info:
            issues.append("❌ Global costmap not being published")
        
        if not self.local_costmap_info:
            issues.append("❌ Local costmap not being published")
        
        if not self.pointcloud_data:
            issues.append("❌ No PointCloud2 data - obstacle layer won't work")
        
        if self.cmd_vel_data:
            recent = [d for d in self.cmd_vel_data if now - d['time'] < 5.0]
            non_zero = [d for d in recent if d['linear_x'] != 0 or d['angular_z'] != 0]
            if not non_zero:
                issues.append("⚠️ cmd_vel is all zeros - robot won't move")
        else:
            issues.append("❌ No cmd_vel being published")
        
        if issues:
            print("\n🔴 ISSUES FOUND:")
            for issue in issues:
                print(f"  {issue}")
        else:
            print("\n🟢 All systems appear operational!")
        
        print(f"{'='*60}\n")
    
    def publish_test_tf(self):
        """Publish test TF transforms"""
        print(f"\n{'='*60}")
        print("PUBLISHING TEST TF")
        print(f"{'='*60}")
        
        tf_pub = roslibpy.Topic(self.ros, '/tf', 'tf2_msgs/TFMessage')
        tf_pub.advertise()
        
        print("Publishing odom → base_link at 20Hz for 10 seconds...")
        
        for i in range(200):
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
            
            if i % 20 == 0:
                print(f"  Published {i} transforms...")
            
            time.sleep(0.05)
        
        print("Done publishing test TF")
        tf_pub.unadvertise()
    
    def run_continuous(self, interval=5.0):
        """Run continuous monitoring"""
        print(f"\nStarting continuous monitoring (every {interval}s)...")
        print("Press Ctrl+C to stop\n")
        
        try:
            while True:
                self.print_diagnostic_report()
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\nStopping monitoring...")


def main():
    parser = argparse.ArgumentParser(description="Move_Base Diagnostic Tool")
    parser.add_argument('--host', type=str, default='localhost',
                       help='rosbridge host (default: localhost)')
    parser.add_argument('--port', type=int, default=9090,
                       help='rosbridge port (default: 9090)')
    parser.add_argument('--continuous', action='store_true',
                       help='Run continuous monitoring')
    parser.add_argument('--publish-test-tf', action='store_true',
                       help='Publish test TF transforms')
    parser.add_argument('--interval', type=float, default=5.0,
                       help='Monitoring interval in seconds (default: 5.0)')
    
    args = parser.parse_args()
    
    diag = MoveBaseDiagnostic(host=args.host, port=args.port)
    
    if not diag.connect():
        return
    
    try:
        # Check topics and services
        diag.check_topics()
        diag.check_services()
        diag.check_params()
        
        # Setup subscribers
        diag.setup_subscribers()
        
        # Wait for data
        print("\n⏳ Waiting 3 seconds for data...")
        time.sleep(3)
        
        if args.publish_test_tf:
            diag.publish_test_tf()
            time.sleep(2)
        
        if args.continuous:
            diag.run_continuous(args.interval)
        else:
            diag.print_diagnostic_report()
            
    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        diag.disconnect()


if __name__ == "__main__":
    main()