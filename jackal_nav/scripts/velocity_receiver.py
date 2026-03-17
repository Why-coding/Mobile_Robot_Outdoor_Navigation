#!/usr/bin/env python
"""
Velocity Receiver for Jackal Robot
====================================

Receives velocity commands via WebSocket from navigation server
and publishes to /cmd_vel ROS topic.

This script runs ON THE JACKAL ROBOT.

Usage:
    rosrun your_package velocity_receiver.py --server-ip 192.168.1.100

Author: Dibyendu Das
Lab: RobotiXX Lab, George Mason University
"""

import rospy
from geometry_msgs.msg import Twist
import websocket
import json
import threading
import time
import argparse


class VelocityReceiver:
    """Receives velocity commands and publishes to ROS"""
    
    def __init__(self, server_ip: str, server_port: int = 8766):
        self.server_url = f"ws://{server_ip}:{server_port}"
        self.ws = None
        self.running = False
        
        # ROS publisher
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        
        # Safety: stop if no commands received
        self.last_cmd_time = time.time()
        self.timeout_seconds = 0.5  # Stop if no command for 0.5s
        
        rospy.loginfo(f"Velocity receiver initialized, connecting to {self.server_url}")
    
    def connect(self):
        """Connect to WebSocket server"""
        while not rospy.is_shutdown() and self.running:
            try:
                rospy.loginfo(f"Connecting to {self.server_url}...")
                self.ws = websocket.WebSocketApp(
                    self.server_url,
                    on_message=self._on_message,
                    on_error=self._on_error,
                    on_close=self._on_close,
                    on_open=self._on_open
                )
                self.ws.run_forever()
                
            except Exception as e:
                rospy.logwarn(f"Connection failed: {e}")
            
            if self.running:
                rospy.loginfo("Reconnecting in 2 seconds...")
                time.sleep(2)
    
    def _on_open(self, ws):
        """Called when connection opens"""
        rospy.loginfo("Connected to navigation server")
    
    def _on_message(self, ws, message):
        """Handle incoming velocity command"""
        try:
            data = json.loads(message)
            
            if data.get('type') == 'velocity':
                v = data.get('linear', 0.0)
                omega = data.get('angular', 0.0)
                
                # Create and publish Twist message
                twist = Twist()
                twist.linear.x = v
                twist.angular.z = omega
                
                self.cmd_vel_pub.publish(twist)
                self.last_cmd_time = time.time()
                
                rospy.logdebug(f"Published cmd_vel: v={v:.3f}, omega={omega:.3f}")
                
        except Exception as e:
            rospy.logwarn(f"Error processing message: {e}")
    
    def _on_error(self, ws, error):
        """Handle WebSocket error"""
        rospy.logwarn(f"WebSocket error: {error}")
    
    def _on_close(self, ws, close_status, close_reason):
        """Handle WebSocket close"""
        rospy.loginfo(f"WebSocket closed: {close_status} - {close_reason}")
    
    def _safety_watchdog(self):
        """Stop robot if no commands received"""
        rate = rospy.Rate(10)  # 10 Hz
        
        while not rospy.is_shutdown() and self.running:
            elapsed = time.time() - self.last_cmd_time
            
            if elapsed > self.timeout_seconds:
                # Send stop command
                twist = Twist()
                self.cmd_vel_pub.publish(twist)
                
            rate.sleep()
    
    def start(self):
        """Start the velocity receiver"""
        self.running = True
        
        # Start safety watchdog in separate thread
        watchdog_thread = threading.Thread(target=self._safety_watchdog)
        watchdog_thread.daemon = True
        watchdog_thread.start()
        
        # Connect (blocking)
        self.connect()
    
    def stop(self):
        """Stop the receiver"""
        self.running = False
        if self.ws:
            self.ws.close()
        
        # Send final stop command
        twist = Twist()
        self.cmd_vel_pub.publish(twist)
        
        rospy.loginfo("Velocity receiver stopped")


def main():
    parser = argparse.ArgumentParser(description="Velocity Receiver for Jackal")
    parser.add_argument("--server-ip", required=True, help="Navigation server IP")
    parser.add_argument("--server-port", type=int, default=8766, help="Server port")
    args = parser.parse_args()
    
    rospy.init_node('velocity_receiver', anonymous=True)
    
    receiver = VelocityReceiver(args.server_ip, args.server_port)
    
    try:
        receiver.start()
    except rospy.ROSInterruptException:
        pass
    finally:
        receiver.stop()


if __name__ == "__main__":
    main()
