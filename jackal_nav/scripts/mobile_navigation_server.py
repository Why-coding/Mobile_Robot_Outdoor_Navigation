#!/usr/bin/env python3
"""
Mobile Navigation Server
============================

Architecture:
- SAM3 segmentation → Static costmap layer (OccupancyGrid)
- Depth Anything → Obstacle layer (PointCloud2)
- move_base handles path planning and velocity generation
- TF broadcast for odom→base_link transform

Author: Dibyendu Das
Lab: RobotiXX Lab, George Mason University
"""

import asyncio
import websockets
import json
import base64
import os
import sys
import time
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple, List, Any
from enum import IntEnum
import logging
import argparse
import threading
import queue
import math
import concurrent.futures

# =============================================================================
# PATH SETUP
# =============================================================================

DEPTH_ANYTHING_PATH = os.path.expanduser(
    "~/Desktop/Google_API_Navigation/Codebase/Depth-Anything-V2/metric_depth"
)
sys.path.insert(0, DEPTH_ANYTHING_PATH)

SAM3_PATH = os.path.expanduser(
    "~/Desktop/Google_API_Navigation/Codebase/sam3"
)
sys.path.insert(0, SAM3_PATH)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# ROS IMPORTS (via roslibpy for remote connection)
# =============================================================================

try:
    import roslibpy
    ROS_AVAILABLE = True
except ImportError:
    logger.warning("roslibpy not available. Install with: pip install roslibpy")
    ROS_AVAILABLE = False


# =============================================================================
# SEMANTIC CLASSES
# =============================================================================

class SemanticClass(IntEnum):
    UNKNOWN = -1
    SIDEWALK = 0      # Traversable
    ROAD = 1          # Traversable but less preferred
    CROSSWALK = 2     # Traversable
    CURB = 3          # Obstacle/boundary
    OBSTACLE = 4      # Obstacle


# Cost values for OccupancyGrid (0-100, -1=unknown)
OCCUPANCY_COSTS = {
    SemanticClass.UNKNOWN: -1,
    SemanticClass.SIDEWALK: 0,      # Free
    SemanticClass.ROAD: 50,         # Prefer sidewalk
    SemanticClass.CROSSWALK: 10,    # OK to cross
    SemanticClass.CURB: 100,        # Lethal
    SemanticClass.OBSTACLE: 100,    # Lethal
}


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class NavigationConfig:
    """Configuration for move_base navigation"""
    
    # WebSocket ports
    android_port: int = 8765
    robot_port: int = 8766
    host: str = "0.0.0.0"
    
    # ROS connection
    ros_host: str = "localhost"
    ros_port: int = 9090
    
    # Model paths
    sam3_config: str = os.path.expanduser(
        "~/Desktop/Google_API_Navigation/Codebase/sam3/sam3.yaml"
    )
    depth_weights: str = os.path.expanduser(
        "~/Desktop/Google_API_Navigation/Codebase/Depth-Anything-V2/metric_depth/checkpoints/depth_anything_v2_metric_vkitti_vitl.pth"
    )
    
    # Camera intrinsics (updated from Android)
    fx: float = 500.0
    fy: float = 500.0
    cx: float = 320.0
    cy: float = 240.0
    image_width: int = 640
    image_height: int = 480
    
    # Camera extrinsics
    camera_height: float = 0.45
    camera_pitch_deg: float = -5.0
    camera_roll_deg: float = 0.0
    
    # Depth processing
    depth_input_size: int = 518
    max_depth: float = 80.0           # vkitti model max depth
    depth_scale: float = 0.15         # Scale factor: model outputs ~5-10x too large
    min_valid_depth: float = 0.3      # Ignore closer than 30cm
    max_valid_depth: float = 10.0     # Ignore farther than 10m for navigation
    
    # Costmap parameters
    costmap_resolution: float = 0.05  # 5cm per cell
    costmap_width: float = 20.0      # 12m wide
    costmap_height: float = 20.0      # 12m tall
    
    # Goal selection
    goal_distance: float = 5.0        # Default goal distance
    min_goal_distance: float = 1.5    # Minimum goal distance
    max_goal_distance: float = 8.0    # Maximum goal distance
    
    # Navigation thresholds
    goal_reached_tolerance: float = 0.5   # Consider goal reached within 0.5m
    resegment_distance: float = 4.0       # Re-segment after moving 4m
    
    # Safety
    emergency_stop_distance: float = 0.30  # E-STOP if obstacle closer than 30cm
    
    # Frame rates
    depth_rate_hz: float = 10.0
    odom_rate_hz: float = 20.0


# =============================================================================
# ROBOT POSE
# =============================================================================

@dataclass
class RobotPose:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    timestamp: float = 0.0
    
    def copy(self):
        return RobotPose(self.x, self.y, self.theta, self.timestamp)


# =============================================================================
# DEPTH ESTIMATOR
# =============================================================================

class DepthEstimator:
    def __init__(self, config: NavigationConfig):
        self.config = config
        self.model = None
        self.device = None
    
    def initialize(self) -> bool:
        try:
            import torch
            from depth_anything_v2.dpt import DepthAnythingV2
            
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            logger.info(f"Depth device: {self.device}")
            
            model_configs = {
                'vitl': {'encoder': 'vitl', 'features': 256, 
                        'out_channels': [256, 512, 1024, 1024]}
            }
            
            self.model = DepthAnythingV2(**{**model_configs['vitl'], 
                                           'max_depth': self.config.max_depth})
            self.model.load_state_dict(torch.load(self.config.depth_weights, 
                                                  map_location=self.device))
            self.model = self.model.to(self.device).eval()
            
            logger.info("Depth estimator initialized")
            return True
            
        except Exception as e:
            logger.error(f"Depth init failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def estimate(self, image: np.ndarray) -> np.ndarray:
        import torch
        
        try:
            with torch.no_grad():
                depth = self.model.infer_image(image, self.config.depth_input_size)
            
            # Debug: log depth statistics (only every 30 frames to reduce spam)
            if hasattr(self, '_depth_log_counter'):
                self._depth_log_counter += 1
            else:
                self._depth_log_counter = 0
            
            if self._depth_log_counter % 30 == 0:
                logger.info(f"DEBUG raw depth: min={depth.min():.2f}, max={depth.max():.2f}, "
                           f"mean={depth.mean():.2f}, shape={depth.shape}")
            
            # ALWAYS apply scale factor - vkitti outputs values ~5-10x too large
            scale = self.config.depth_scale
            if scale == 1.0:
                scale = 0.15  # Default scale if not set properly
                if self._depth_log_counter % 30 == 0:
                    logger.warning(f"depth_scale was 1.0, forcing to {scale}")
            
            depth = depth * scale
            
            if self._depth_log_counter % 30 == 0:
                logger.info(f"DEBUG scaled depth (x{scale}): min={depth.min():.2f}, max={depth.max():.2f}")
            
            return depth
            
        except torch.cuda.OutOfMemoryError:
            logger.error("CUDA OOM in depth estimation, clearing cache and retrying...")
            torch.cuda.empty_cache()
            
            # Retry with smaller input
            with torch.no_grad():
                depth = self.model.infer_image(image, 392)  # Smaller size
            
            scale = self.config.depth_scale if self.config.depth_scale != 1.0 else 0.15
            depth = depth * scale
            
            return depth


# =============================================================================
# SAM3 SEGMENTER 
# =============================================================================

class SAM3Segmenter:
    
    def __init__(self, config: NavigationConfig):
        self.config = config
        self.sam3 = None
        self.color_map = None
        self.initialized = False
    
    def initialize(self) -> bool:
        try:
            import yaml
            from sam3 import get_sam3
            
            if not os.path.exists(self.config.sam3_config):
                logger.error(f"SAM3 config not found: {self.config.sam3_config}")
                return False
            
            with open(self.config.sam3_config, 'r') as f:
                cfg = yaml.safe_load(f)
            
            self.color_map = np.array(cfg.get('color_map', [])).reshape(-1, 3)
            self.sam3 = get_sam3(self.config.sam3_config, use_repo=True)
            self.initialized = True
            logger.info("SAM3 initialized")
            return True
            
        except Exception as e:
            logger.error(f"SAM3 init failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def segment(self, image: np.ndarray) -> np.ndarray:
        
        from PIL import Image
        from sam3 import SAMKeys
        
        h, w = image.shape[:2]
        
        if not self.initialized:
            logger.warning("SAM3 not initialized, returning obstacle map")
            return np.full((h, w), SemanticClass.OBSTACLE, dtype=np.int8)
        
        try:
            start_time = time.time()
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            results = self.sam3.segment(pil_image)
            
            class_map = np.full((h, w), SemanticClass.OBSTACLE, dtype=np.int8)
            
            labels = results.get(SAMKeys.labels, [])
            masks = results.get(SAMKeys.masks, [])
            
            logger.info(f"SAM3 returned {len(labels)} detections")
            
            # Track class counts for debugging
            class_pixel_counts = {cls: 0 for cls in SemanticClass}
            
            # Collect all detections first, then apply in priority order
            # Priority: OBSTACLE < ROAD < CROSSWALK < CURB < SIDEWALK
            detections_by_priority = {0: [], 1: [], 2: [], 3: [], 4: []}  # priority -> list of (mask, class)
            
            priority_map = {
                SemanticClass.OBSTACLE: 0,
                SemanticClass.ROAD: 1,
                SemanticClass.CROSSWALK: 2,
                SemanticClass.CURB: 3,
                SemanticClass.SIDEWALK: 4,  # Highest priority
            }
            
            for idx in range(len(labels)):
                label_idx = labels[idx]
                mask = np.array(masks[idx])
                
                if mask.shape[:2] != (h, w):
                    mask = cv2.resize(mask.astype(np.float32), (w, h)) > 0.5
                else:
                    mask = mask > 0.5
                
                pixel_count = np.sum(mask)
                
                if label_idx < len(self.color_map):
                    color = tuple(self.color_map[label_idx].astype(int))
                    semantic_class = self._color_to_class(color)
                    priority = priority_map.get(semantic_class, 0)
                    detections_by_priority[priority].append((mask, semantic_class, pixel_count))
                    
                    # Debug: print each detection
                    class_names = {0: "SIDEWALK", 1: "ROAD", 2: "CROSSWALK", 3: "CURB", 4: "OBSTACLE"}
                    logger.info(f"  Detection {idx}: label_idx={label_idx}, "
                               f"color=RGB({color[0]},{color[1]},{color[2]}), "
                               f"class={class_names.get(semantic_class, '?')}, "
                               f"pixels={pixel_count}, priority={priority}")
            
            # Apply masks in priority order (lowest first, highest last)
            for priority in sorted(detections_by_priority.keys()):
                for mask, semantic_class, pixel_count in detections_by_priority[priority]:
                    class_map[mask] = semantic_class
                    class_pixel_counts[semantic_class] += pixel_count
            
            # Log final class distribution
            logger.info(f"SAM3 class distribution: "
                       f"SIDEWALK={class_pixel_counts[SemanticClass.SIDEWALK]}, "
                       f"ROAD={class_pixel_counts[SemanticClass.ROAD]}, "
                       f"CROSSWALK={class_pixel_counts[SemanticClass.CROSSWALK]}, "
                       f"CURB={class_pixel_counts[SemanticClass.CURB]}, "
                       f"OBSTACLE={class_pixel_counts[SemanticClass.OBSTACLE]}")
            
            elapsed = time.time() - start_time
            logger.info(f"SAM3 segmentation completed in {elapsed:.2f}s")
            
            return class_map
            
        except Exception as e:
            logger.error(f"SAM3 segmentation error: {e}")
            import traceback
            traceback.print_exc()
            return np.full((h, w), SemanticClass.OBSTACLE, dtype=np.int8)
    
    def _color_to_class(self, rgb: tuple) -> int:
        """
        Map SAM3 color to semantic class.
        
        SAM3 color scheme (from sam3.yaml):
        - White (255,255,255) = sidewalk → SIDEWALK (traversable)
        - Blue (0,0,255) = road → ROAD (traversable)
        - Green (0,255,0) = crosswalk → CROSSWALK (traversable)
        - Black (0,0,0) = curb → CURB (obstacle)
        - Gray (~128,128,128) = UNDETECTED → OBSTACLE
        
        Everything undetected by SAM3 appears gray and should be treated as obstacle.
        """
        r, g, b = rgb
        
        # White = sidewalk (traversable)
        if r > 240 and g > 240 and b > 240:
            return SemanticClass.SIDEWALK
        
        # Blue = road (traversable)
        if r < 50 and g < 50 and b > 200:
            return SemanticClass.ROAD
        
        # Green = crosswalk (traversable)
        if r < 50 and g > 200 and b < 50:
            return SemanticClass.CROSSWALK
        
        # Black = curb (obstacle)
        if r < 30 and g < 30 and b < 30:
            return SemanticClass.CURB
        
        # Everything else (including gray) = OBSTACLE
        return SemanticClass.OBSTACLE


# =============================================================================
# PROJECTION UTILITIES
# =============================================================================

class ProjectionUtils:
    """Utilities for projecting between image, camera, and world frames"""
    
    def __init__(self, config: NavigationConfig):
        self.config = config
        self._update_matrices()
    
    def _update_matrices(self):
        """Precompute projection matrices"""
        pitch = np.radians(self.config.camera_pitch_deg)
        roll = np.radians(self.config.camera_roll_deg)
        
        # Rotation matrices
        self.R_pitch = np.array([
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)]
        ])
        
        self.R_roll = np.array([
            [1, 0, 0],
            [0, np.cos(roll), -np.sin(roll)],
            [0, np.sin(roll), np.cos(roll)]
        ])
        
        # Combined rotation: camera to robot base
        self.R_cam_to_robot = self.R_roll @ self.R_pitch
    
    def pixel_to_camera(self, u: float, v: float, depth: float) -> Tuple[float, float, float]:
        """Convert pixel + depth to camera frame coordinates"""
        x_cam = (u - self.config.cx) * depth / self.config.fx
        y_cam = (v - self.config.cy) * depth / self.config.fy
        z_cam = depth
        return x_cam, y_cam, z_cam
    
    def camera_to_robot(self, x_cam: float, y_cam: float, z_cam: float) -> Tuple[float, float, float]:
        """Convert camera frame to robot base frame"""
        # Camera: X-right, Y-down, Z-forward
        # Robot: X-forward, Y-left, Z-up
        
        # Apply camera rotation (pitch/roll)
        p_cam = np.array([x_cam, y_cam, z_cam])
        p_rotated = self.R_cam_to_robot @ p_cam
        
        # Convert axes
        x_robot = p_rotated[2]   # Camera Z -> Robot X
        y_robot = -p_rotated[0]  # Camera X -> Robot -Y
        z_robot = -p_rotated[1] + self.config.camera_height  # Camera Y -> Robot -Z + height
        
        return x_robot, y_robot, z_robot
    
    def robot_to_odom(self, x_robot: float, y_robot: float, 
                      robot_pose: RobotPose) -> Tuple[float, float]:
        """Transform point from robot frame to odom frame"""
        cos_th = np.cos(robot_pose.theta)
        sin_th = np.sin(robot_pose.theta)
        
        x_odom = robot_pose.x + x_robot * cos_th - y_robot * sin_th
        y_odom = robot_pose.y + x_robot * sin_th + y_robot * cos_th
        
        return x_odom, y_odom
    
    def depth_to_pointcloud(self, depth: np.ndarray, 
                            robot_pose: RobotPose) -> np.ndarray:
        """
        Convert depth image to 3D pointcloud in odom frame.
        
        Returns:
            Nx3 array of (x, y, z) points in odom frame
        """
        h, w = depth.shape
        
        # Create pixel grids
        u = np.arange(w, dtype=np.float32)
        v = np.arange(h, dtype=np.float32)
        u_grid, v_grid = np.meshgrid(u, v)
        
        # Back-project to camera frame
        z_cam = depth
        x_cam = (u_grid - self.config.cx) * z_cam / self.config.fx
        y_cam = (v_grid - self.config.cy) * z_cam / self.config.fy
        
        # Stack and reshape
        points_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
        points_cam = points_cam.reshape(-1, 3)
        
        # Apply rotation
        points_rotated = (self.R_cam_to_robot @ points_cam.T).T
        
        # Convert to robot frame
        x_robot = points_rotated[:, 2]
        y_robot = -points_rotated[:, 0]
        z_robot = -points_rotated[:, 1] + self.config.camera_height
        
        # Transform to odom frame
        cos_th = np.cos(robot_pose.theta)
        sin_th = np.sin(robot_pose.theta)
        
        x_odom = robot_pose.x + x_robot * cos_th - y_robot * sin_th
        y_odom = robot_pose.y + x_robot * sin_th + y_robot * cos_th
        
        # Stack result
        points_odom = np.stack([x_odom, y_odom, z_robot], axis=-1)
        
        return points_odom
    
    def segmentation_to_occupancy(self, segmentation: np.ndarray, 
                                   depth: np.ndarray,
                                   anchor_pose: RobotPose) -> Tuple[np.ndarray, dict]:
        """
        Convert segmentation to OccupancyGrid in odom frame.
        
        """
        h, w = depth.shape
        
        # Grid dimensions
        grid_w = int(self.config.costmap_width / self.config.costmap_resolution)
        grid_h = int(self.config.costmap_height / self.config.costmap_resolution)
        
        # Initialize grid as unknown
        grid = np.full((grid_h, grid_w), -1, dtype=np.int8)
        
        # Grid origin (centered on anchor pose, robot at center)
        origin_x = anchor_pose.x - self.config.costmap_width / 2
        origin_y = anchor_pose.y - self.config.costmap_height / 2
        
        # Project each pixel
        u_coords = np.arange(w, dtype=np.float32)
        v_coords = np.arange(h, dtype=np.float32)
        u_grid_img, v_grid_img = np.meshgrid(u_coords, v_coords)
        
        # Back-project
        z_cam = depth
        x_cam = (u_grid_img - self.config.cx) * z_cam / self.config.fx
        y_cam = (v_grid_img - self.config.cy) * z_cam / self.config.fy
        
        # Stack and transform
        points_cam = np.stack([x_cam.flatten(), y_cam.flatten(), z_cam.flatten()], axis=0)
        points_rotated = self.R_cam_to_robot @ points_cam
        
        x_robot = points_rotated[2, :]
        y_robot = -points_rotated[0, :]
        z_robot = -points_rotated[1, :] + self.config.camera_height
        
        # Transform to odom
        cos_th = np.cos(anchor_pose.theta)
        sin_th = np.sin(anchor_pose.theta)
        
        x_odom = anchor_pose.x + x_robot * cos_th - y_robot * sin_th
        y_odom = anchor_pose.y + x_robot * sin_th + y_robot * cos_th
        
        # Valid depth mask - ONLY check depth range, NO floor filtering!
        # SAM3 segmentation is the source of truth for what's traversable
        depth_flat = depth.flatten()
        valid_mask = (depth_flat > self.config.min_valid_depth) & \
                     (depth_flat < self.config.max_valid_depth)
        
        # Convert to grid coordinates
        grid_x = ((x_odom - origin_x) / self.config.costmap_resolution).astype(np.int32)
        grid_y = ((y_odom - origin_y) / self.config.costmap_resolution).astype(np.int32)
        
        # Get semantic classes
        seg_flat = segmentation.flatten()
        
        # In-bounds mask (valid depth + within grid)
        in_bounds = (grid_x >= 0) & (grid_x < grid_w) & \
                    (grid_y >= 0) & (grid_y < grid_h) & valid_mask
        
        # Debug: Check what semantic classes exist in the segmentation
        unique_classes, class_counts_raw = np.unique(seg_flat, return_counts=True)
        logger.info(f"DEBUG seg_flat unique classes: {dict(zip(unique_classes.tolist(), class_counts_raw.tolist()))}")
        
        # Debug: count semantic classes being added
        class_counts = {cls: 0 for cls in SemanticClass}
        
        for i in np.where(in_bounds)[0]:
            gx, gy = grid_x[i], grid_y[i]
            semantic_class = seg_flat[i]
            cost = OCCUPANCY_COSTS.get(semantic_class, 100)
            
            # Count classes
            if semantic_class in class_counts:
                class_counts[semantic_class] += 1
            
            # Keep maximum cost (obstacles override free space)
            if grid[gy, gx] == -1 or cost > grid[gy, gx]:
                grid[gy, gx] = cost
        
        # Log class distribution
        logger.info(f"Costmap classes: sidewalk={class_counts.get(SemanticClass.SIDEWALK, 0)}, "
                   f"road={class_counts.get(SemanticClass.ROAD, 0)}, "
                   f"obstacle={class_counts.get(SemanticClass.OBSTACLE, 0)}, "
                   f"curb={class_counts.get(SemanticClass.CURB, 0)}, "
                   f"total={sum(class_counts.values())}")
        
        grid_info = {
            'resolution': self.config.costmap_resolution,
            'width': grid_w,
            'height': grid_h,
            'origin_x': origin_x,
            'origin_y': origin_y,
            'origin_theta': 0.0
        }
        
        return grid, grid_info


# =============================================================================
# GOAL SELECTOR
# =============================================================================

class GoalSelector:
    """Select goal X based on navigation instructions and traversable area"""
    
    def __init__(self, config: NavigationConfig, projection: ProjectionUtils):
        self.config = config
        self.projection = projection
    
    def select_goal(self, segmentation: np.ndarray, depth: np.ndarray,
                    robot_pose: RobotPose, 
                    nav_instruction: str = "STRAIGHT",
                    distance_to_turn: float = float('inf')) -> Tuple[float, float]:
        """
        Select goal X based on traversable area and navigation instruction.
        
        """
        h, w = depth.shape
        
        # Find traversable pixels (sidewalk, road, crosswalk)
        traversable = (segmentation == SemanticClass.SIDEWALK) | \
                      (segmentation == SemanticClass.ROAD) | \
                      (segmentation == SemanticClass.CROSSWALK)
        
        # Also require valid depth
        valid_depth = (depth > self.config.min_valid_depth) & \
                      (depth < self.config.max_valid_depth)
        
        valid_pixels = traversable & valid_depth
        
        if not np.any(valid_pixels):
            # No valid pixels - set goal straight ahead at min distance
            logger.warning("No traversable pixels found, using default goal")
            goal_x_robot = self.config.min_goal_distance
            goal_y_robot = 0.0
        else:
            # Strategy based on navigation instruction
            if "LEFT" in nav_instruction.upper():
                goal_x_robot, goal_y_robot = self._select_goal_direction(
                    depth, valid_pixels, "LEFT", distance_to_turn)
            elif "RIGHT" in nav_instruction.upper():
                goal_x_robot, goal_y_robot = self._select_goal_direction(
                    depth, valid_pixels, "RIGHT", distance_to_turn)
            else:
                # STRAIGHT - find furthest traversable point near center
                goal_x_robot, goal_y_robot = self._select_goal_straight(
                    depth, valid_pixels, distance_to_turn)
        
        # Transform to odom frame
        goal_x_odom, goal_y_odom = self.projection.robot_to_odom(
            goal_x_robot, goal_y_robot, robot_pose)
        
        logger.info(f"Selected goal: robot=({goal_x_robot:.2f}, {goal_y_robot:.2f}), "
                   f"odom=({goal_x_odom:.2f}, {goal_y_odom:.2f})")
        
        return goal_x_odom, goal_y_odom
    
    def _select_goal_straight(self, depth: np.ndarray, valid_pixels: np.ndarray,
                               max_distance: float) -> Tuple[float, float]:
        """Select goal straight ahead"""
        h, w = depth.shape
        
        # Focus on center column region
        center_start = int(w * 0.3)
        center_end = int(w * 0.7)
        
        # Find valid pixels in center region
        center_valid = valid_pixels.copy()
        center_valid[:, :center_start] = False
        center_valid[:, center_end:] = False
        
        if not np.any(center_valid):
            center_valid = valid_pixels  # Fall back to full image
        
        # Find the furthest valid pixel (largest depth)
        center_depth = np.where(center_valid, depth, 0)
        
        # Clamp to max distance
        effective_max = min(max_distance - 0.5, self.config.max_goal_distance)
        center_depth = np.minimum(center_depth, effective_max)
        
        # Find pixel with maximum forward distance
        # Weight by being near center column
        u_coords = np.arange(w)
        center_weight = 1.0 - np.abs(u_coords - w/2) / (w/2)
        center_weight = center_weight.reshape(1, -1)
        
        weighted_depth = center_depth * center_weight
        
        max_idx = np.argmax(weighted_depth)
        v_best, u_best = np.unravel_index(max_idx, weighted_depth.shape)
        
        if weighted_depth[v_best, u_best] > 0:
            depth_val = depth[v_best, u_best]
            # Convert pixel to robot frame
            x_cam, y_cam, z_cam = self.projection.pixel_to_camera(u_best, v_best, depth_val)
            x_robot, y_robot, _ = self.projection.camera_to_robot(x_cam, y_cam, z_cam)
        else:
            # Fallback
            x_robot = self.config.goal_distance
            y_robot = 0.0
        
        # Clamp distance
        x_robot = np.clip(x_robot, self.config.min_goal_distance, 
                          self.config.max_goal_distance)
        
        return x_robot, y_robot
    
    def _select_goal_direction(self, depth: np.ndarray, valid_pixels: np.ndarray,
                                direction: str, distance_to_turn: float) -> Tuple[float, float]:
        """Select goal in a specific direction (for turns)"""
        h, w = depth.shape
        
        # If turn is soon, go straight but short of the turn
        if distance_to_turn < self.config.goal_distance:
            # Go to just before the turn
            x_robot = max(distance_to_turn - 0.5, self.config.min_goal_distance)
            y_robot = 0.0  # Stay centered until turn
            return x_robot, y_robot
        
        # Turn is far, go straight for now
        return self._select_goal_straight(depth, valid_pixels, distance_to_turn)


# =============================================================================
# ROS BRIDGE (using roslibpy)
# =============================================================================

class ROSBridge:
    """
    Bridge to ROS via rosbridge WebSocket.
    
    Publishes:
    - /semantic_costmap (OccupancyGrid) - SAM3 segmentation for global costmap
    - /depth_scan (LaserScan) - Depth obstacles for local costmap
    - /tf - odom → base_link transform
    - /move_base_simple/goal - Navigation goals
    """
    
    def __init__(self, config: NavigationConfig):
        self.config = config
        self.ros = None
        self.connected = False
        
        # Publishers
        self.occupancy_pub = None   # SAM3 → OccupancyGrid for global costmap
        self.laserscan_pub = None   # Depth → LaserScan for local costmap
        self.goal_pub = None
        self.tf_pub = None
        
        # Subscribers
        self.cmd_vel_callback = None
        self.cmd_vel_sub = None
        
        # LaserScan parameters
        self.scan_angle_min = -1.0  # ~-57 degrees
        self.scan_angle_max = 1.0   # ~+57 degrees  
        self.scan_angle_increment = 0.01  # ~0.57 degrees per ray
        self.num_rays = int((self.scan_angle_max - self.scan_angle_min) / self.scan_angle_increment)
    
    def connect(self) -> bool:
        """Connect to rosbridge"""
        if not ROS_AVAILABLE:
            logger.error("roslibpy not available")
            return False
        
        try:
            self.ros = roslibpy.Ros(host=self.config.ros_host, port=self.config.ros_port)
            self.ros.run()
            
            if not self.ros.is_connected:
                logger.error("Failed to connect to rosbridge")
                return False
            
            logger.info(f"Connected to rosbridge at {self.config.ros_host}:{self.config.ros_port}")
            
            # OccupancyGrid publisher for SAM3 segmentation (global costmap)
            self.occupancy_pub = roslibpy.Topic(
                self.ros, '/semantic_costmap', 'nav_msgs/OccupancyGrid')
            self.occupancy_pub.advertise()
            
            # PointCloud2 publisher for depth obstacles (local costmap)
            # PointCloud2 allows height filtering, unlike LaserScan which assumes flat plane
            self.pointcloud_pub = roslibpy.Topic(
                self.ros, '/depth_points', 'sensor_msgs/PointCloud2')
            self.pointcloud_pub.advertise()
            
            # Goal publisher
            self.goal_pub = roslibpy.Topic(
                self.ros, '/move_base_simple/goal', 'geometry_msgs/PoseStamped')
            self.goal_pub.advertise()
            
            # TF publisher
            self.tf_pub = roslibpy.Topic(
                self.ros, '/tf', 'tf2_msgs/TFMessage')
            self.tf_pub.advertise()
            
            # Subscribe to cmd_vel from move_base
            self.cmd_vel_sub = roslibpy.Topic(
                self.ros, '/cmd_vel', 'geometry_msgs/Twist')
            
            # Subscribe to move_base status (to detect ABORTED state)
            self.move_base_status_sub = roslibpy.Topic(
                self.ros, '/move_base/status', 'actionlib_msgs/GoalStatusArray')
            
            # Subscribe to move_base result (to detect when goal is aborted/succeeded)
            self.move_base_result_sub = roslibpy.Topic(
                self.ros, '/move_base/result', 'move_base_msgs/MoveBaseActionResult')
            
            logger.info("Advertised topics: /semantic_costmap (SAM3), /depth_points (PointCloud2), /move_base_simple/goal, /tf")
            
            # Publish initial empty semantic costmap to prevent move_base blocking
            self._publish_initial_semantic_costmap()
            
            self.connected = True
            return True
            
        except Exception as e:
            logger.error(f"ROS connection failed: {e}")
            return False
    
    def _publish_initial_semantic_costmap(self):
        """
        Publish an initial 'free' semantic costmap so move_base doesn't block.
        This costmap marks everything as free (0) - will be replaced by real
        segmentation data once SAM3 runs.
        
        """
        now = time.time()
        secs = int(now)
        nsecs = int((now - secs) * 1e9)
        
        # Create a free costmap (all zeros = free space)
        width = 400   # 20m at 0.05m resolution
        height = 400
        resolution = 0.05
        
        # All free (cost = 0)
        data = [0] * (width * height)
        
        msg = {
            'header': {
                'seq': 0,
                'stamp': {'secs': secs, 'nsecs': nsecs},
                'frame_id': 'odom'
            },
            'info': {
                'map_load_time': {'secs': secs, 'nsecs': nsecs},
                'resolution': resolution,
                'width': width,
                'height': height,
                'origin': {
                    'position': {'x': -10.0, 'y': -10.0, 'z': 0.0},
                    'orientation': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0}
                }
            },
            'data': data
        }
        
        # Store the initial map so we can keep publishing it
        self._initial_semantic_map = msg
        self._real_semantic_map_received = False
        
        try:
            # Publish multiple times to ensure it's received
            for i in range(5):
                self.occupancy_pub.publish(roslibpy.Message(msg))
                time.sleep(0.1)
            logger.info("Published initial empty semantic costmap (all free) x5")
        except Exception as e:
            logger.error(f"Failed to publish initial costmap: {e}")
    
    def disconnect(self):
        """Disconnect from rosbridge"""
        if self.ros and self.ros.is_connected:
            if self.occupancy_pub:
                self.occupancy_pub.unadvertise()
            if self.pointcloud_pub:
                self.pointcloud_pub.unadvertise()
            if self.goal_pub:
                self.goal_pub.unadvertise()
            if self.tf_pub:
                self.tf_pub.unadvertise()
            
            self.ros.terminate()
            self.connected = False
    
    def publish_tf(self, robot_pose: RobotPose):
        """Broadcast odom → base_link transform"""
        if not self.connected:
            return
        
        # Quaternion from yaw
        qz = np.sin(robot_pose.theta / 2)
        qw = np.cos(robot_pose.theta / 2)
        
        now = time.time()
        secs = int(now)
        nsecs = int((now - secs) * 1e9)
        
        tf_msg = {
            'transforms': [{
                'header': {
                    'seq': 0,
                    'stamp': {'secs': secs, 'nsecs': nsecs},
                    'frame_id': 'odom'
                },
                'child_frame_id': 'base_link',
                'transform': {
                    'translation': {
                        'x': robot_pose.x,
                        'y': robot_pose.y,
                        'z': 0.0
                    },
                    'rotation': {
                        'x': 0.0,
                        'y': 0.0,
                        'z': qz,
                        'w': qw
                    }
                }
            }]
        }
        
        try:
            self.tf_pub.publish(roslibpy.Message(tf_msg))
        except Exception as e:
            logger.error(f"TF publish error: {e}")
    
    def publish_occupancy_grid(self, grid: np.ndarray, grid_info: dict):
        """
        Publish OccupancyGrid from SAM3 segmentation.
        This is the GLOBAL costmap layer - updated when robot stops for segmentation.
        """
        if not self.connected:
            return
        
        now = time.time()
        secs = int(now)
        nsecs = int((now - secs) * 1e9)
        
        # Flatten grid (row-major)
        data = grid.flatten().tolist()
        
        msg = {
            'header': {
                'seq': 0,
                'stamp': {'secs': secs, 'nsecs': nsecs},
                'frame_id': 'odom'
            },
            'info': {
                'map_load_time': {'secs': secs, 'nsecs': nsecs},
                'resolution': grid_info['resolution'],
                'width': grid_info['width'],
                'height': grid_info['height'],
                'origin': {
                    'position': {
                        'x': grid_info['origin_x'],
                        'y': grid_info['origin_y'],
                        'z': 0.0
                    },
                    'orientation': {
                        'x': 0.0,
                        'y': 0.0,
                        'z': 0.0,
                        'w': 1.0
                    }
                }
            },
            'data': data
        }
        
        try:
            self.occupancy_pub.publish(roslibpy.Message(msg))
            logger.info(f"Published semantic costmap: {grid_info['width']}x{grid_info['height']}")
        except Exception as e:
            logger.error(f"OccupancyGrid publish error: {e}")
    
    def publish_pointcloud(self, depth: np.ndarray, config: NavigationConfig):
        """
        Convert depth image to PointCloud2 and publish.

        """
        if not self.connected:
            return
        
        import struct
        import base64
        
        h, w = depth.shape
        
        # Initialize empty arrays (will be filled if obstacles found)
        x_final = np.array([], dtype=np.float32)
        y_final = np.array([], dtype=np.float32)
        z_final = np.array([], dtype=np.float32)
        
        # Subsample for performance (every 4th pixel)
        step = 4
        rows = np.arange(0, h, step)
        cols = np.arange(0, w, step)
        
        # Create pixel coordinate grids
        v_grid, u_grid = np.meshgrid(rows, cols, indexing='ij')
        v_flat = v_grid.flatten()
        u_flat = u_grid.flatten()
        
        # Get depth values at subsampled points
        depth_flat = depth[v_flat, u_flat]
        
        # Filter valid depths
        valid_mask = (depth_flat > config.min_valid_depth) & (depth_flat < config.max_valid_depth)
        
        # Only process if we have valid depth readings
        if np.sum(valid_mask) > 0:
            u_valid = u_flat[valid_mask]
            v_valid = v_flat[valid_mask]
            d_valid = depth_flat[valid_mask]
            
            # Project to 3D camera coordinates
            x_cam = (u_valid - config.cx) * d_valid / config.fx
            y_cam = (v_valid - config.cy) * d_valid / config.fy
            z_cam = d_valid
            
            # Transform to robot base_link frame
            # Camera is pitched down, so we rotate around X axis
            pitch = np.radians(config.camera_pitch_deg)
            cos_p, sin_p = np.cos(pitch), np.sin(pitch)
            
            # Rotate around X axis (pitch)
            y_rotated = y_cam * cos_p - z_cam * sin_p
            z_rotated = y_cam * sin_p + z_cam * cos_p
            
            # Camera to robot frame:
            x_robot = z_rotated  # Forward
            y_robot = -x_cam     # Left
            z_robot = -y_rotated + config.camera_height  # Up (add camera height)
            
            min_obstacle_height = 0.10  # Points below 10cm are floor
            max_obstacle_height = 2.0   # Points above this are ceiling/sky
            height_mask = (z_robot > min_obstacle_height) & (z_robot < max_obstacle_height)
            
            # Filter by range (obstacles in front of robot)
            range_mask = (x_robot > 0.2) & (x_robot < config.max_valid_depth)
            
            final_mask = height_mask & range_mask
            
            if np.sum(final_mask) > 0:
                x_final = x_robot[final_mask].astype(np.float32)
                y_final = y_robot[final_mask].astype(np.float32)
                z_final = z_robot[final_mask].astype(np.float32)
        
        num_points = len(x_final)
        
        # Pack points as binary (x, y, z as float32)
        if num_points > 0:
            points_array = np.column_stack([x_final, y_final, z_final]).astype(np.float32)
            points_binary = points_array.tobytes()
        else:
            points_binary = b''
        
        points_b64 = base64.b64encode(points_binary).decode('ascii')
        
        now = time.time()
        secs = int(now)
        nsecs = int((now - secs) * 1e9)
        
        cloud_msg = {
            'header': {
                'seq': 0,
                'stamp': {'secs': secs, 'nsecs': nsecs},
                'frame_id': 'base_link'
            },
            'height': 1,
            'width': num_points,
            'fields': [
                {'name': 'x', 'offset': 0, 'datatype': 7, 'count': 1},  # FLOAT32
                {'name': 'y', 'offset': 4, 'datatype': 7, 'count': 1},
                {'name': 'z', 'offset': 8, 'datatype': 7, 'count': 1}
            ],
            'is_bigendian': False,
            'point_step': 12,  # 3 floats * 4 bytes
            'row_step': num_points * 12,
            'data': points_b64,
            'is_dense': True
        }
        
        try:
            self.pointcloud_pub.publish(roslibpy.Message(cloud_msg))
        except Exception as e:
            logger.error(f"PointCloud2 publish error: {e}")
    
    def publish_goal(self, goal_x: float, goal_y: float, goal_theta: float = 0.0):
        """Publish goal to move_base"""
        if not self.connected:
            return
        
        now = time.time()
        secs = int(now)
        nsecs = int((now - secs) * 1e9)
        
        qz = np.sin(goal_theta / 2)
        qw = np.cos(goal_theta / 2)
        
        msg = {
            'header': {
                'seq': 0,
                'stamp': {'secs': secs, 'nsecs': nsecs},
                'frame_id': 'odom'
            },
            'pose': {
                'position': {
                    'x': goal_x,
                    'y': goal_y,
                    'z': 0.0
                },
                'orientation': {
                    'x': 0.0,
                    'y': 0.0,
                    'z': qz,
                    'w': qw
                }
            }
        }
        
        try:
            self.goal_pub.publish(roslibpy.Message(msg))
            logger.info(f"Published goal: ({goal_x:.2f}, {goal_y:.2f})")
        except Exception as e:
            logger.error(f"Goal publish error: {e}")
    
    def subscribe_cmd_vel(self, callback):
        """Subscribe to cmd_vel from move_base"""
        if not self.connected:
            return
        
        self.cmd_vel_callback = callback
        self.cmd_vel_sub.subscribe(self._on_cmd_vel)
    
    def _on_cmd_vel(self, msg):
        """Handle cmd_vel message"""
        if self.cmd_vel_callback:
            linear = msg['linear']['x']
            angular = msg['angular']['z']
            self.cmd_vel_callback(linear, angular)
    
    def subscribe_move_base_status(self, callback):
        """Subscribe to move_base status to detect ABORTED state"""
        if not self.connected:
            return
        
        self.move_base_status_callback = callback
        self.move_base_status_sub.subscribe(self._on_move_base_status)
    
    def _on_move_base_status(self, msg):
        """
        Handle move_base status message.
        
        Status codes (actionlib_msgs/GoalStatus):
        0 = PENDING
        1 = ACTIVE
        2 = PREEMPTED
        3 = SUCCEEDED
        4 = ABORTED
        5 = REJECTED
        6 = PREEMPTING
        7 = RECALLING
        8 = RECALLED
        9 = LOST
        """
        if self.move_base_status_callback:
            status_list = msg.get('status_list', [])
            if status_list:
                # Get the most recent status
                latest = status_list[-1]
                status_code = latest.get('status', 0)
                goal_id = latest.get('goal_id', {}).get('id', '')
                self.move_base_status_callback(status_code, goal_id)


# =============================================================================
# NAVIGATION STATE MACHINE
# =============================================================================

class NavigationState:
    IDLE = "IDLE"
    SEGMENTING = "SEGMENTING"
    NAVIGATING = "NAVIGATING"
    GOAL_REACHED = "GOAL_REACHED"
    BLOCKED = "BLOCKED"
    EMERGENCY_STOP = "EMERGENCY_STOP"
    COMPLETE = "COMPLETE"


# =============================================================================
# MAIN NAVIGATION SERVER
# =============================================================================

class MoveBaseNavigationServer:
    """
    Main navigation server using move_base architecture.
    """
    
    def __init__(self, config: NavigationConfig):
        self.config = config
        
        # Components
        self.depth_estimator = DepthEstimator(config)
        self.sam3_segmenter = SAM3Segmenter(config)
        self.projection = ProjectionUtils(config)
        self.goal_selector = GoalSelector(config, self.projection)
        self.ros_bridge = ROSBridge(config)
        
        # Connection state
        self.android_connected = False
        self.robot_connected = False
        self.android_ws = None
        self.robot_ws = None
        
        # Navigation state
        self.state = NavigationState.IDLE
        self.robot_pose = RobotPose()
        self.anchor_pose = None  # Pose when SAM3 was run
        
        # Route info
        self.route_info = None
        self.waypoints = []
        self.current_step_idx = 0
        
        # Goal tracking
        self.current_goal = None  # (x, y) in odom frame
        self.goal_reached_count = 0
        
        # move_base status tracking
        self.move_base_status = 0  # 0=PENDING, 1=ACTIVE, 4=ABORTED, 3=SUCCEEDED
        self.move_base_aborted = False
        self.fallback_active = False
        self.zero_cmd_vel_count = 0  # Count consecutive zero velocities
        
        # Static map (from SAM3)
        self.static_map = None
        self.static_map_info = None
        
        # Latest data
        self.latest_image = None
        self.latest_depth = None
        self.latest_cmd_vel = (0.0, 0.0)
        self._last_cmd_vel_time = 0.0  # Track when cmd_vel was last received
        
        # Stats
        self.frame_count = 0
        
        # Frame timing tracking (for diagnostics)
        self.last_frame_time = 0.0
        self.last_depth_time = 0.0
        self.frames_received = 0
        self.frame_rate = 0.0
        self.depth_age = 0.0  # How old is latest_depth in seconds
        
        # Persistent thread pool executor (avoid creating/destroying per frame)
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        
        # Segmentation state (for non-blocking segmentation)
        self.is_segmenting_active = False
        
        # Data saving (DISABLED to prevent server freeze)
        # The cv2.imwrite calls were blocking the event loop for 14+ seconds
        self.save_data = False  # Changed from True - disable to test performance
        self.session_dir = None
        self.sensor_data_file = None
        self.save_queue = None
        self.save_thread = None
        
        # Auto-start navigation when both connected
        self.auto_start = False
        
        self._init_data_saving()
    
    def initialize(self) -> bool:
        """Initialize all components"""
        logger.info("Initializing MoveBase Navigation Server...")
        
        # Initialize depth estimator
        if not self.depth_estimator.initialize():
            logger.error("Depth estimator init failed")
            return False
        
        # Initialize SAM3 (optional for indoor)
        if not self.sam3_segmenter.initialize():
            logger.warning("SAM3 init failed - will use depth-only mode")
        
        # Connect to ROS
        if not self.ros_bridge.connect():
            logger.warning("ROS bridge connection failed - running without move_base")
        else:
            # Subscribe to cmd_vel
            self.ros_bridge.subscribe_cmd_vel(self._on_cmd_vel)
            # Subscribe to move_base status (to detect ABORTED)
            self.ros_bridge.subscribe_move_base_status(self._on_move_base_status)
        
        logger.info("Server initialized")
        return True
    
    def _init_data_saving(self):
        """Initialize data saving directory and background thread"""
        if not self.save_data:
            return
        
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = os.path.join(os.getcwd(), "nav_sessions", f"movebase_{timestamp}")
        os.makedirs(os.path.join(self.session_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(self.session_dir, "depth"), exist_ok=True)
        os.makedirs(os.path.join(self.session_dir, "segmentation"), exist_ok=True)
        os.makedirs(os.path.join(self.session_dir, "costmap"), exist_ok=True)
        
        # Create sensor data CSV
        self.sensor_csv_path = os.path.join(self.session_dir, "sensor_data.csv")
        self.sensor_data_file = open(self.sensor_csv_path, 'w')
        self.sensor_data_file.write(
            "frame_id,timestamp,state,odom_x,odom_y,odom_theta,"
            "goal_x,goal_y,linear_vel,angular_vel,min_depth\n"
        )
        
        # Background save queue and thread
        self.save_queue = queue.Queue(maxsize=100)
        self.save_thread = threading.Thread(target=self._save_thread_loop, daemon=True)
        self.save_thread.start()
        
        logger.info(f"Data saving to: {self.session_dir} (background thread)")
    
    def _save_thread_loop(self):
        """Background thread that saves data without blocking main loop"""
        save_count = 0
        while True:
            try:
                save_data = self.save_queue.get(timeout=1.0)
                if save_data is None:
                    break  # Shutdown signal
                
                # Handle different save types
                if isinstance(save_data, tuple) and len(save_data) == 3 and save_data[0] == 'segmentation':
                    # Segmentation save: ('segmentation', path, image)
                    _, path, image = save_data
                    cv2.imwrite(path, image)
                    logger.info(f"Saved segmentation: {path}")
                else:
                    # Regular frame save
                    self._do_save_frame(*save_data)
                
                save_count += 1
                if save_count % 100 == 0:
                    logger.info(f"Saved {save_count} items to disk")
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Save thread error: {e}")
                import traceback
                traceback.print_exc()
    
    def _do_save_frame(self, frame_id: int, image: np.ndarray, depth: np.ndarray,
                       segmentation: np.ndarray, costmap: np.ndarray,
                       state: str, odom_x: float, odom_y: float, odom_theta: float,
                       goal_x: float, goal_y: float, linear_vel: float, angular_vel: float,
                       min_depth: float):
        """Actually save frame data (runs in background thread)"""
        try:
            # Save original image
            if image is not None:
                img_path = os.path.join(self.session_dir, "images", f"frame_{frame_id:06d}.jpg")
                cv2.imwrite(img_path, image)
            
            # Save depth visualization
            if depth is not None:
                depth_max = depth.max()
                if depth_max > 0:
                    depth_vis = (depth / depth_max * 255).astype(np.uint8)
                    depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)
                    depth_path = os.path.join(self.session_dir, "depth", f"frame_{frame_id:06d}.jpg")
                    cv2.imwrite(depth_path, depth_color)
            
            # Save segmentation visualization
            if segmentation is not None:
                seg_vis = self._visualize_segmentation(segmentation)
                seg_path = os.path.join(self.session_dir, "segmentation", f"frame_{frame_id:06d}.jpg")
                cv2.imwrite(seg_path, seg_vis)
            
            # Save costmap visualization
            if costmap is not None:
                h, w = costmap.shape
                costmap_vis = np.zeros((h, w, 3), dtype=np.uint8)
                costmap_vis[costmap < 0] = [255, 0, 0]      # Unknown = blue
                costmap_vis[(costmap >= 0) & (costmap < 50)] = [0, 255, 0]   # Free = green
                costmap_vis[(costmap >= 50) & (costmap < 100)] = [0, 255, 255]  # Medium = yellow
                costmap_vis[costmap >= 100] = [0, 0, 255]   # Obstacle = red
                costmap_path = os.path.join(self.session_dir, "costmap", f"frame_{frame_id:06d}.jpg")
                cv2.imwrite(costmap_path, costmap_vis)
            
            # Write CSV row
            self.sensor_data_file.write(
                f"{frame_id},{time.time()},{state},{odom_x:.4f},{odom_y:.4f},{odom_theta:.4f},"
                f"{goal_x:.4f},{goal_y:.4f},{linear_vel:.4f},{angular_vel:.4f},{min_depth:.4f}\n"
            )
            self.sensor_data_file.flush()
            
        except Exception as e:
            logger.error(f"Error saving frame {frame_id}: {e}")
    
    def _queue_save(self, frame_id: int, image: np.ndarray, depth: np.ndarray,
                    segmentation: np.ndarray, costmap: np.ndarray,
                    state: str, odom_x: float, odom_y: float, odom_theta: float,
                    goal_x: float, goal_y: float, linear_vel: float, angular_vel: float,
                    min_depth: float):
        """Queue frame data for background saving (non-blocking)"""
        if not self.save_data or self.session_dir is None or self.save_queue is None:
            return
        
        try:
            # Make copies to avoid race conditions
            image_copy = image.copy() if image is not None else None
            depth_copy = depth.copy() if depth is not None else None
            seg_copy = segmentation.copy() if segmentation is not None else None
            costmap_copy = costmap.copy() if costmap is not None else None
            
            save_data = (
                frame_id, image_copy, depth_copy, seg_copy, costmap_copy,
                state, odom_x, odom_y, odom_theta,
                goal_x, goal_y, linear_vel, angular_vel, min_depth
            )
            
            # Non-blocking put
            try:
                self.save_queue.put_nowait(save_data)
            except queue.Full:
                if frame_id % 100 == 0:
                    logger.warning(f"Save queue full, dropping frame {frame_id}")
                    
        except Exception as e:
            logger.error(f"Error queueing frame {frame_id}: {e}")
    
    def _queue_segmentation_save(self, path: str, image: np.ndarray):
        """Queue segmentation image for background saving (non-blocking)"""
        if not self.save_data or self.session_dir is None:
            return
        
        # Queue the save operation instead of spawning a new thread
        # This uses the existing save_queue and background save thread
        if self.save_queue is not None:
            self.save_queue.put(('segmentation', path, image))
        else:
            # Fallback: save directly if queue not available
            try:
                cv2.imwrite(path, image)
                logger.info(f"Saved segmentation: {path}")
            except Exception as e:
                logger.error(f"Error saving segmentation: {e}")
    
    def _save_route_info(self):
        """Save route info to JSON file"""
        if not self.save_data or self.session_dir is None or not self.route_info:
            return
        
        try:
            route_path = os.path.join(self.session_dir, "route_info.json")
            with open(route_path, 'w') as f:
                json.dump(self.route_info, f, indent=2)
            logger.info(f"Saved route info to {route_path}")
        except Exception as e:
            logger.error(f"Error saving route info: {e}")
    
    def _on_cmd_vel(self, linear: float, angular: float):
        """Handle cmd_vel from move_base"""
        self.latest_cmd_vel = (linear, angular)
        self._last_cmd_vel_time = time.time()  # Track when we last received cmd_vel
        
        # Track consecutive zero velocities
        if linear == 0.0 and angular == 0.0:
            self.zero_cmd_vel_count += 1
        else:
            self.zero_cmd_vel_count = 0
    
    def _on_move_base_status(self, status_code: int, goal_id: str):
        """
        Handle move_base status updates.
        
        Status codes:
        0 = PENDING, 1 = ACTIVE, 2 = PREEMPTED, 3 = SUCCEEDED,
        4 = ABORTED, 5 = REJECTED, 6 = PREEMPTING, 7 = RECALLING,
        8 = RECALLED, 9 = LOST
        """
        self.move_base_status = status_code
        
        if status_code == 4:  # ABORTED
            if not self.move_base_aborted:
                logger.warning("move_base ABORTED goal - switching to fallback controller")
                self.move_base_aborted = True
                self.fallback_active = True
        elif status_code == 3:  # SUCCEEDED
            logger.info("move_base SUCCEEDED - goal reached")
            self.move_base_aborted = False
            self.fallback_active = False
        elif status_code == 1:  # ACTIVE
            self.move_base_aborted = False
    
    async def start(self):
        """Start WebSocket servers"""
        android_server = await websockets.serve(
            self.handle_android,
            self.config.host,
            self.config.android_port,
            max_size=50 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=60
        )
        
        robot_server = await websockets.serve(
            self.handle_robot,
            self.config.host,
            self.config.robot_port,
            ping_interval=20,
            ping_timeout=60
        )
        
        logger.info("=" * 60)
        logger.info("MOVE_BASE NAVIGATION SERVER")
        logger.info("=" * 60)
        logger.info(f"Android port: {self.config.android_port}")
        logger.info(f"Robot port:   {self.config.robot_port}")
        logger.info(f"ROS bridge:   {self.config.ros_host}:{self.config.ros_port}")
        logger.info("")
        logger.info("Architecture:")
        logger.info("  - SAM3 → Static costmap layer")
        logger.info("  - Depth → Obstacle pointcloud")
        logger.info("  - move_base → Path planning + DWA")
        logger.info("=" * 60)
        
        # Start background TF publisher task
        tf_task = asyncio.create_task(self._tf_publisher_loop())
        
        # Start background PointCloud publisher task (keeps sensor alive during SAM3)
        pointcloud_task = asyncio.create_task(self._pointcloud_publisher_loop())
        
        # Start background semantic costmap publisher (publishes initial map until SAM3 runs)
        semantic_task = asyncio.create_task(self._semantic_costmap_publisher_loop())
        
        await asyncio.gather(
            android_server.wait_closed(),
            robot_server.wait_closed(),
            tf_task,
            pointcloud_task,
            semantic_task
        )
    
    async def _tf_publisher_loop(self):
        """Background task to publish TF at fixed rate (prevents timeout during SAM3)"""
        rate_hz = 20  # 20 Hz TF publishing
        interval = 1.0 / rate_hz
        
        # Wait for ROS bridge to be fully connected before starting
        # This prevents publishing TF before rosbridge/move_base are ready
        logger.info("TF publisher waiting for ROS bridge connection...")
        while not self.ros_bridge.connected:
            await asyncio.sleep(0.5)
        
        # Additional delay to let move_base initialize its TF listener
        logger.info("ROS bridge connected, waiting 2s for move_base to initialize...")
        await asyncio.sleep(3.0)
        
        logger.info(f"Started background TF publisher at {rate_hz} Hz")
        
        while True:
            try:
                # Publish TF using latest robot pose
                # NOTE: Publish even without robot connection - move_base needs TF!
                if self.ros_bridge.connected:
                    self.ros_bridge.publish_tf(self.robot_pose)
                
                await asyncio.sleep(interval)
                
            except asyncio.CancelledError:
                logger.info("TF publisher task cancelled")
                break
            except Exception as e:
                logger.error(f"TF publisher error: {e}")
                await asyncio.sleep(0.1)
    
    async def _semantic_costmap_publisher_loop(self):
        """
        Background task to keep publishing semantic costmap.
        
        - Before SAM3 runs: publish initial empty map (all free)
        - After SAM3 runs: publish the real semantic map
        
        This ensures StaticLayer always has a map, preventing blocking.
        """
        rate_hz = 1  # 1 Hz is enough for static map
        interval = 1.0 / rate_hz
        
        # Wait for ROS bridge
        while not self.ros_bridge.connected:
            await asyncio.sleep(0.5)
        
        logger.info("Started background semantic costmap publisher at 1 Hz")
        
        while True:
            try:
                if self.ros_bridge.connected:
                    # Check if we have a real semantic map from SAM3
                    if self.static_map is not None and self.static_map_info is not None:
                        # Publish real semantic map
                        self.ros_bridge.publish_occupancy_grid(
                            self.static_map, self.static_map_info)
                    elif hasattr(self.ros_bridge, '_initial_semantic_map'):
                        # Publish initial empty map
                        self.ros_bridge.occupancy_pub.publish(
                            roslibpy.Message(self.ros_bridge._initial_semantic_map))
                
                await asyncio.sleep(interval)
                
            except asyncio.CancelledError:
                logger.info("Semantic costmap publisher task cancelled")
                break
            except Exception as e:
                logger.error(f"Semantic costmap publisher error: {e}")
                await asyncio.sleep(0.1)
                await asyncio.sleep(0.1)
    
    async def _pointcloud_publisher_loop(self):
        """
        Background task to publish PointCloud2 at fixed rate.
        
        """
        rate_hz = 5  # 5 Hz PointCloud publishing (move_base expects every 0.2s = 5Hz)
        interval = 1.0 / rate_hz
        stale_warning_interval = 5.0  # Warn every 5 seconds if depth is stale
        last_stale_warning = 0.0
        
        logger.info(f"Started background PointCloud publisher at {rate_hz} Hz")
        
        while True:
            try:
                current_time = time.time()
                
                # Calculate depth age
                if self.last_depth_time > 0:
                    self.depth_age = current_time - self.last_depth_time
                else:
                    self.depth_age = float('inf')
                
                # Publish PointCloud using latest depth
                if self.ros_bridge.connected and self.latest_depth is not None:
                    self.ros_bridge.publish_pointcloud(self.latest_depth, self.config)
                    
                    # Warn if depth is getting stale (Android not sending frames)
                    if self.depth_age > 2.0 and (current_time - last_stale_warning) > stale_warning_interval:
                        logger.warning(f"⚠️ Depth data is {self.depth_age:.1f}s old - Android may have stopped sending frames")
                        last_stale_warning = current_time
                        
                elif self.ros_bridge.connected:
                    # No depth yet - publish empty cloud as heartbeat
                    self._publish_empty_pointcloud()
                
                await asyncio.sleep(interval)
                
            except asyncio.CancelledError:
                logger.info("PointCloud publisher task cancelled")
                break
            except Exception as e:
                logger.error(f"PointCloud publisher error: {e}")
                await asyncio.sleep(0.1)
    
    def _publish_empty_pointcloud(self):
        """Publish an empty PointCloud2 message as a heartbeat"""
        import base64
        
        if not self.ros_bridge.connected:
            return
        
        now = time.time()
        secs = int(now)
        nsecs = int((now - secs) * 1e9)
        
        cloud_msg = {
            'header': {
                'seq': 0,
                'stamp': {'secs': secs, 'nsecs': nsecs},
                'frame_id': 'base_link'
            },
            'height': 1,
            'width': 0,
            'fields': [
                {'name': 'x', 'offset': 0, 'datatype': 7, 'count': 1},
                {'name': 'y', 'offset': 4, 'datatype': 7, 'count': 1},
                {'name': 'z', 'offset': 8, 'datatype': 7, 'count': 1}
            ],
            'is_bigendian': False,
            'point_step': 12,
            'row_step': 0,
            'data': '',
            'is_dense': True
        }
        
        try:
            self.ros_bridge.pointcloud_pub.publish(roslibpy.Message(cloud_msg))
        except Exception as e:
            pass  
    
    async def handle_android(self, websocket):
        """Handle Android connection"""
        logger.info(f"Android connected: {websocket.remote_address}")
        self.android_connected = True
        self.android_ws = websocket
        
        # Check if both connected
        await self._check_both_connected()
        
        try:
            async for message in websocket:
                await self._handle_android_message(message)
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            logger.info("Android disconnected")
            self.android_connected = False
            self.android_ws = None
    
    async def handle_robot(self, websocket):
        """Handle robot connection"""
        logger.info(f"Robot connected: {websocket.remote_address}")
        self.robot_connected = True
        self.robot_ws = websocket
        
        # Check if both connected
        await self._check_both_connected()
        
        try:
            async for message in websocket:
                await self._handle_robot_message(message)
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            logger.info("Robot disconnected")
            self.robot_connected = False
            self.robot_ws = None
    
    async def _check_both_connected(self):
        """Check if both Android and Robot are connected, auto-start if enabled"""
        if self.android_connected and self.robot_connected:
            logger.info("=" * 60)
            logger.info("BOTH CONNECTED - Ready for navigation!")
            logger.info("=" * 60)
            
            if self.auto_start and self.state == NavigationState.IDLE:
                logger.info("Auto-starting navigation...")
                await self._start_navigation()
    
    async def _handle_android_message(self, message: str):
        """Handle message from Android"""
        try:
            data = json.loads(message)
            msg_type = data.get('type', 'frame')
            
            if msg_type == 'frame':
                await self._handle_frame(data)
            elif msg_type == 'route':
                await self._handle_route(data)
            elif msg_type == 'start_navigation':
                await self._start_navigation()
            elif msg_type == 'stop_navigation':
                await self._stop_navigation()
                
        except Exception as e:
            logger.error(f"Android message error: {e}")
            import traceback
            traceback.print_exc()
    
    async def _handle_robot_message(self, message: str):
        """Handle message from robot"""
        try:
            data = json.loads(message)
            
            if data.get('type') == 'odom':
                self.robot_pose.x = data.get('x', 0)
                self.robot_pose.y = data.get('y', 0)
                self.robot_pose.theta = data.get('theta', 0)
                self.robot_pose.timestamp = data.get('timestamp', time.time())
                
                # Broadcast TF
                self.ros_bridge.publish_tf(self.robot_pose)
        
        except Exception as e:
            logger.error(f"Robot message error: {e}")
    
    async def _handle_route(self, data: dict):
        """Handle route information from Android"""
        self.route_info = data.get('route', {})
        
        # Extract waypoints
        waypoints_raw = self.route_info.get('waypoints', [])
        steps = self.route_info.get('steps', [])
        
        logger.info(f"Received route with {len(waypoints_raw)} waypoints, {len(steps)} steps")
        
        # Save route info
        if self.session_dir:
            route_path = os.path.join(self.session_dir, "route_info.json")
            with open(route_path, 'w') as f:
                json.dump(self.route_info, f, indent=2)
    
    async def _start_navigation(self):
        """Start navigation"""
        logger.info("Starting navigation...")
        self.state = NavigationState.SEGMENTING
        self.anchor_pose = self.robot_pose.copy()
    
    async def _stop_navigation(self):
        """Stop navigation"""
        logger.info("Stopping navigation...")
        self.state = NavigationState.IDLE
        await self._send_cmd_vel(0.0, 0.0)
    
    def shutdown(self):
        """Clean up resources"""
        logger.info("Shutting down navigation server...")
        
        # Shutdown thread pool executor
        if hasattr(self, 'executor') and self.executor:
            self.executor.shutdown(wait=False)
        
        # Disconnect ROS
        if self.ros_bridge:
            self.ros_bridge.disconnect()
        
        logger.info("Shutdown complete")
    
    async def _handle_frame(self, data: dict):
        """Handle camera frame from Android"""
        
        # Track frame timing
        current_time = time.time()
        if self.last_frame_time > 0:
            frame_interval = current_time - self.last_frame_time
            # Exponential moving average for frame rate
            self.frame_rate = 0.9 * self.frame_rate + 0.1 * (1.0 / frame_interval) if frame_interval > 0 else self.frame_rate
        self.last_frame_time = current_time
        self.frames_received += 1
        self.frame_count += 1
        
        # Decode image
        image_b64 = data.get('image', '')
        try:
            image_bytes = base64.b64decode(image_b64)
            image_array = np.frombuffer(image_bytes, dtype=np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            if image is None:
                return
            self.latest_image = image
        except Exception as e:
            logger.error(f"Image decode error: {e}")
            return
        
        # Update camera intrinsics
        intrinsics = data.get('cameraIntrinsics', {})
        if intrinsics:
            self.config.fx = intrinsics.get('fx', self.config.fx)
            self.config.fy = intrinsics.get('fy', self.config.fy)
            self.config.cx = intrinsics.get('cx', self.config.cx)
            self.config.cy = intrinsics.get('cy', self.config.cy)
            self.projection._update_matrices()
        
        # Run depth estimation using PERSISTENT executor (not created per frame)
        loop = asyncio.get_event_loop()
        
        def run_depth_sync():
            return self.depth_estimator.estimate(image)
        
        depth = await loop.run_in_executor(self.executor, run_depth_sync)
        
        self.latest_depth = depth
        self.last_depth_time = time.time()
        
        
        # === STATE MACHINE ===
        
        if self.state == NavigationState.IDLE:
            # Just publish TF and PointCloud, don't navigate
            pass
        
        elif self.state == NavigationState.SEGMENTING:
            # Stop robot while segmenting
            await self._send_cmd_vel(0.0, 0.0)
            
            if not self.is_segmenting_active:
                self.is_segmenting_active = True
                asyncio.create_task(self._run_segmentation_background(image, depth))
        
        elif self.state == NavigationState.NAVIGATING:
            # Check for emergency stop
            if self._check_emergency_stop(depth):
                self.state = NavigationState.EMERGENCY_STOP
                await self._send_cmd_vel(0.0, 0.0)
                logger.warning("EMERGENCY STOP - obstacle too close!")
                return
            
            # Check if goal reached
            if self._check_goal_reached():
                self.state = NavigationState.GOAL_REACHED
                logger.info("Goal X reached, will re-segment")
                return
            
            # Check if should re-segment (moved too far)
            if self._should_resegment():
                self.state = NavigationState.SEGMENTING
                logger.info("Traveled far, re-segmenting")
                return
            
            # Get cmd_vel from move_base OR use fallback
            linear, angular = self.latest_cmd_vel
            
            
            if linear == 0.0 and angular == 0.0 and self.current_goal is not None:
                if self.zero_cmd_vel_count > 50:  # ~5 seconds of zeros
                    logger.warning(f"move_base stuck for {self.zero_cmd_vel_count} frames - triggering re-segmentation")
                    self.state = NavigationState.SEGMENTING
                    self.zero_cmd_vel_count = 0
                    return
            
            # Only send what move_base commands - no fallback override!
            await self._send_cmd_vel(linear, angular)
        
        elif self.state == NavigationState.GOAL_REACHED:
            # Re-segment for next goal
            self.state = NavigationState.SEGMENTING
        
        elif self.state == NavigationState.EMERGENCY_STOP:
            # Wait for obstacle to clear
            await self._send_cmd_vel(0.0, 0.0)
            if not self._check_emergency_stop(depth):
                logger.info("Obstacle cleared, resuming")
                self.state = NavigationState.NAVIGATING
        
        # === SAVE DATA (background thread) ===
        # Get min depth for logging
        valid_depth = depth[(depth > 0.1) & (depth < self.config.max_valid_depth)]
        min_depth = np.percentile(valid_depth, 5) if len(valid_depth) > 0 else 0.0
        
        # Get goal coordinates
        goal_x = self.current_goal[0] if self.current_goal else 0.0
        goal_y = self.current_goal[1] if self.current_goal else 0.0
        
        # Get current velocity
        linear_vel, angular_vel = self.latest_cmd_vel
        
        # Queue for background saving
        self._queue_save(
            self.frame_count, image, depth, 
            None,  # segmentation (only saved during _run_segmentation)
            self.static_map,  # costmap
            self.state, self.robot_pose.x, self.robot_pose.y, self.robot_pose.theta,
            goal_x, goal_y, linear_vel, angular_vel, min_depth
        )
        
        # Log status with Android connection health
        if self.frame_count % 30 == 0:
            logger.info(f"Frame {self.frame_count}: state={self.state}, "
                       f"pose=({self.robot_pose.x:.2f}, {self.robot_pose.y:.2f}) | "
                       f"📱 Android: {self.frame_rate:.1f} FPS, depth_age={self.depth_age:.2f}s")
    
    async def _run_segmentation_background(self, image: np.ndarray, depth: np.ndarray):
        """
        Wrapper for _run_segmentation that handles the background task.
        Ensures is_segmenting_active flag is reset even if segmentation fails.
        """
        try:
            await self._run_segmentation(image, depth)
        except Exception as e:
            logger.error(f"Background segmentation failed: {e}")
            # On failure, go back to navigating with fallback
            self.state = NavigationState.NAVIGATING
            self.fallback_active = True
        finally:
            # CRITICAL: Reset the flag so we can segment again later
            self.is_segmenting_active = False
    
    async def _run_segmentation(self, image: np.ndarray, depth: np.ndarray):
        """Run SAM3 and create static map - runs heavy computation in thread"""
        import torch
        
        logger.info("Running SAM3 segmentation (robot stopped)...")
        
        # Clear CUDA cache before running SAM3 (Depth model uses a lot of memory)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info(f"CUDA memory before SAM3: {torch.cuda.memory_allocated()/1e9:.2f}GB allocated")
        
        # Record anchor pose
        self.anchor_pose = self.robot_pose.copy()
        
        # Run SAM3 in persistent thread pool (NOT creating new executor each time!)
        loop = asyncio.get_event_loop()
        
        def run_sam3_sync():
            """Synchronous SAM3 processing"""
            return self.sam3_segmenter.segment(image)
        
        # Use the persistent executor to avoid thread creation overhead
        segmentation = await loop.run_in_executor(self.executor, run_sam3_sync)
        
        # Clear CUDA cache after SAM3
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Create occupancy grid (fast operation, ok to do in main thread)
        grid, grid_info = self.projection.segmentation_to_occupancy(
            segmentation, depth, self.anchor_pose)
        
        self.static_map = grid
        self.static_map_info = grid_info
        
        # Publish to ROS
        self.ros_bridge.publish_occupancy_grid(grid, grid_info)
        
        # Select goal
        nav_instruction = self._get_current_instruction()
        distance_to_turn = self._get_distance_to_turn()
        
        goal_x, goal_y = self.goal_selector.select_goal(
            segmentation, depth, self.robot_pose, nav_instruction, distance_to_turn)
        
        self.current_goal = (goal_x, goal_y)
        
        # Reset fallback state - give move_base a fresh chance
        self.move_base_aborted = False
        self.fallback_active = False
        self.zero_cmd_vel_count = 0
        
        # Send goal to move_base
        self.ros_bridge.publish_goal(goal_x, goal_y)
        
        # Transition to navigating FIRST (before saving files!)
        self.state = NavigationState.NAVIGATING
        logger.info(f"Segmentation complete, navigating to goal ({goal_x:.2f}, {goal_y:.2f})")
        
        # Queue file saving for background thread (non-blocking)
        if self.session_dir:
            seg_path = os.path.join(self.session_dir, "segmentation", 
                                    f"frame_{self.frame_count:06d}.jpg")
            seg_vis = self._visualize_segmentation(segmentation)
            
            # Queue the save operation for background thread
            self._queue_segmentation_save(seg_path, seg_vis)
    
    def _save_raw_sam3_visualization(self, image: np.ndarray, path: str):
        """Save raw SAM3 output visualization for debugging"""
        try:
            from PIL import Image as PILImage
            from sam3 import SAMKeys
            
            if not self.sam3_segmenter.initialized:
                return
            
            h, w = image.shape[:2]
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = PILImage.fromarray(image_rgb)
            
            results = self.sam3_segmenter.sam3.segment(pil_image)
            
            # Create visualization with SAM3's actual colors
            raw_vis = np.full((h, w, 3), 128, dtype=np.uint8)  # Gray = undetected
            
            labels = results.get(SAMKeys.labels, [])
            masks = results.get(SAMKeys.masks, [])
            
            for idx in range(len(labels)):
                label_idx = labels[idx]
                mask = np.array(masks[idx])
                
                if mask.shape[:2] != (h, w):
                    mask = cv2.resize(mask.astype(np.float32), (w, h)) > 0.5
                else:
                    mask = mask > 0.5
                
                if label_idx < len(self.sam3_segmenter.color_map):
                    color = self.sam3_segmenter.color_map[label_idx]
                    raw_vis[mask] = [color[2], color[1], color[0]]  # RGB to BGR
            
            cv2.imwrite(path, raw_vis)
            logger.info(f"Saved raw SAM3 visualization to {path}")
            
        except Exception as e:
            logger.error(f"Failed to save raw SAM3 viz: {e}")
    
    def _check_emergency_stop(self, depth: np.ndarray) -> bool:
        """Check if any obstacle is too close"""
        h, w = depth.shape
        
        # Check center region at close range (bottom center of image = floor in front)
        center_region = depth[int(h*0.5):int(h*0.9), int(w*0.3):int(w*0.7)]
        
        valid = center_region[(center_region > 0.1) & (center_region < self.config.max_valid_depth)]
        
        if len(valid) > 0:
            min_depth = np.percentile(valid, 5)  # 5th percentile
            
            # Debug logging every 50 frames
            if self.frame_count % 50 == 0:
                logger.info(f"DEBUG depth: min={valid.min():.2f}m, 5th%={min_depth:.2f}m, "
                           f"median={np.median(valid):.2f}m, threshold={self.config.emergency_stop_distance}m")
            
            if min_depth < self.config.emergency_stop_distance:
                logger.warning(f"E-STOP: min_depth={min_depth:.2f}m < threshold={self.config.emergency_stop_distance}m")
                return True
        
        return False
    
    def _check_goal_reached(self) -> bool:
        """Check if current goal is reached"""
        if self.current_goal is None:
            return False
        
        dx = self.current_goal[0] - self.robot_pose.x
        dy = self.current_goal[1] - self.robot_pose.y
        dist = np.sqrt(dx*dx + dy*dy)
        
        return dist < self.config.goal_reached_tolerance
    
    def _should_resegment(self) -> bool:
        """Check if robot has moved far enough to need re-segmentation"""
        if self.anchor_pose is None:
            return False
        
        dx = self.robot_pose.x - self.anchor_pose.x
        dy = self.robot_pose.y - self.anchor_pose.y
        dist = np.sqrt(dx*dx + dy*dy)
        
        return dist > self.config.resegment_distance
    
    def _compute_fallback_velocity(self, depth: np.ndarray) -> Tuple[float, float]:
        """
        Simple reactive velocity control when move_base isn't responding.
        Uses depth image to avoid obstacles and heads toward goal.
        Includes backward movement when completely stuck.
        """
        if self.current_goal is None:
            return 0.0, 0.0
        
        # Compute angle to goal
        dx = self.current_goal[0] - self.robot_pose.x
        dy = self.current_goal[1] - self.robot_pose.y
        goal_angle = math.atan2(dy, dx)
        angle_error = goal_angle - self.robot_pose.theta
        
        # Normalize angle to [-pi, pi]
        while angle_error > math.pi:
            angle_error -= 2 * math.pi
        while angle_error < -math.pi:
            angle_error += 2 * math.pi
        
        # Check obstacles in depth image
        h, w = depth.shape
        
        # Use UPPER portion of image to avoid floor detection (camera pitched down)
        upper_region = depth[int(h*0.2):int(h*0.5), :]  # Top 20-50% of image
        left_region = upper_region[:, :int(w*0.33)]
        center_region = upper_region[:, int(w*0.33):int(w*0.67)]
        right_region = upper_region[:, int(w*0.67):]
        
        def get_min_depth(region):
            valid = region[(region > 0.5) & (region < 10.0)]
            if len(valid) > 0:
                return np.percentile(valid, 10)
            return 10.0
        
        min_left = get_min_depth(left_region)
        min_center = get_min_depth(center_region)
        min_right = get_min_depth(right_region)
        
        # Default velocities
        max_linear = 0.6
        max_angular = 0.8
        backup_speed = -0.2  # Backward speed
        
        # CASE 1: All directions blocked - BACK UP
        if min_center < 0.8 and min_left < 1.0 and min_right < 1.0:
            linear = backup_speed
            # Turn slightly while backing up toward more open side
            if min_left > min_right:
                angular = -0.3  # Back up while turning right (will face left after)
            else:
                angular = 0.3   # Back up while turning left (will face right after)
            if self.frame_count % 30 == 0:
                logger.info(f"FALLBACK BACKUP: L={min_left:.1f}m C={min_center:.1f}m R={min_right:.1f}m | vel=({linear:.2f}, {angular:.2f})")
        
        # CASE 2: Center blocked but sides open - turn toward open side
        elif min_center < 1.2:
            linear = 0.1  # Slow forward
            if min_left > min_right:
                angular = max_angular  # Turn left
            else:
                angular = -max_angular  # Turn right
        
        # CASE 3: Center partially blocked - slow down and steer
        elif min_center < 2.5:
            linear = max_linear * 0.6
            angular = np.clip(angle_error * 0.8, -max_angular, max_angular)
        
        # CASE 4: Clear path - full speed toward goal
        else:
            linear = max_linear
            angular = np.clip(angle_error * 0.5, -max_angular * 0.7, max_angular * 0.7)
        
        # Log occasionally
        if self.frame_count % 50 == 0:
            logger.info(f"FALLBACK: L={min_left:.1f}m C={min_center:.1f}m R={min_right:.1f}m | "
                       f"angle_err={math.degrees(angle_error):.1f}° | vel=({linear:.2f}, {angular:.2f})")
        
        return linear, angular
    
    def _get_current_instruction(self) -> str:
        """Get current navigation instruction from route"""
        if not self.route_info:
            return "STRAIGHT"
        
        steps = self.route_info.get('steps', [])
        if self.current_step_idx < len(steps):
            return steps[self.current_step_idx].get('maneuver', 'STRAIGHT')
        
        return "STRAIGHT"
    
    def _get_distance_to_turn(self) -> float:
        """Get distance to next turn from route"""
        if not self.route_info:
            return float('inf')
        
        steps = self.route_info.get('steps', [])
        if self.current_step_idx < len(steps):
            return steps[self.current_step_idx].get('distance', float('inf'))
        
        return float('inf')
    
    def _visualize_segmentation(self, segmentation: np.ndarray) -> np.ndarray:
        """Create color visualization of segmentation - matches RAW SAM3 colors"""
        h, w = segmentation.shape
        vis = np.full((h, w, 3), 128, dtype=np.uint8)  # Gray = undetected (same as raw)
        
        # Use SAME colors as SAM3 raw output (BGR format for OpenCV)
        colors = {
            SemanticClass.SIDEWALK: (255, 255, 255),   # White
            SemanticClass.ROAD: (255, 0, 0),           # Blue (BGR)
            SemanticClass.CROSSWALK: (0, 255, 0),     # Green (BGR)
            SemanticClass.CURB: (0, 0, 0),            # Black
            SemanticClass.OBSTACLE: (128, 128, 128),   # Gray (undetected)
        }
        
        for cls, color in colors.items():
            vis[segmentation == cls] = color
        
        return vis
    
    async def _send_cmd_vel(self, linear: float, angular: float):
        """Send velocity command to robot.
        
        SAFETY: Only send non-zero commands if move_base is actively sending.
        If cmd_vel is stale (no updates for >2 seconds), send zero.
        """
        if not self.robot_connected or self.robot_ws is None:
            if self.frame_count % 30 == 0:
                logger.warning("Cannot send cmd_vel - robot not connected")
            return
        
        # SAFETY CHECK: If ROS bridge is disconnected, send zero
        if not self.ros_bridge.connected:
            linear, angular = 0.0, 0.0
            if self.frame_count % 30 == 0:
                logger.warning("ROS bridge disconnected - stopping robot")
        
        # SAFETY CHECK: If cmd_vel is stale (no updates for >2s), send zero
        # This handles case where Docker is stopped but robot is still connected
        cmd_vel_age = time.time() - getattr(self, '_last_cmd_vel_time', 0)
        if cmd_vel_age > 2.0 and (linear != 0.0 or angular != 0.0):
            logger.warning(f"cmd_vel is stale ({cmd_vel_age:.1f}s old) - stopping robot for safety")
            linear, angular = 0.0, 0.0
        
        try:
            msg = json.dumps({
                'type': 'cmd_vel',
                'linear': linear,
                'angular': angular,
                'timestamp': time.time()
            })
            await self.robot_ws.send(msg)
            
            # Log cmd_vel periodically
            if self.frame_count % 30 == 0 and (abs(linear) > 0.01 or abs(angular) > 0.01):
                logger.info(f"Sent cmd_vel: linear={linear:.2f}, angular={angular:.2f}")
        except Exception as e:
            logger.error(f"Send cmd_vel error: {e}")


# =============================================================================
# MAIN
# =============================================================================

async def main():
    parser = argparse.ArgumentParser(description='MoveBase Navigation Server')
    parser.add_argument('--android-port', type=int, default=8765)
    parser.add_argument('--robot-port', type=int, default=8766)
    parser.add_argument('--ros-host', type=str, default='localhost')
    parser.add_argument('--ros-port', type=int, default=9090)
    parser.add_argument('--depth-scale', type=float, default=0.2,
                        help='Depth scale factor (default: 0.2 for Depth Anything V2 vkitti)')
    parser.add_argument('--auto-start', action='store_true',
                       help='Auto-start navigation when both Android and Robot connect')
    parser.add_argument('--test-sam3', type=str, default=None,
                       help='Test SAM3 on a single image and exit')
    
    args = parser.parse_args()
    
    # Quick SAM3 test mode
    if args.test_sam3:
        await test_sam3_standalone(args.test_sam3)
        return
    
    config = NavigationConfig(
        android_port=args.android_port,
        robot_port=args.robot_port,
        ros_host=args.ros_host,
        ros_port=args.ros_port,
        depth_scale=args.depth_scale
    )
    
    server = MoveBaseNavigationServer(config)
    server.auto_start = args.auto_start
    
    if args.auto_start:
        logger.info("Auto-start ENABLED - will begin navigation when both connect")
    
    if not server.initialize():
        logger.error("Server init failed")
        return
    
    await server.start()


async def test_sam3_standalone(image_path: str):
    """Quick test of SAM3 on a single image"""
    logger.info(f"Testing SAM3 on: {image_path}")
    
    if not os.path.exists(image_path):
        logger.error(f"Image not found: {image_path}")
        return
    
    # Load image
    image = cv2.imread(image_path)
    logger.info(f"Image shape: {image.shape}")
    
    # Initialize SAM3
    config = NavigationConfig()
    segmenter = SAM3Segmenter(config)
    
    if not segmenter.initialize():
        logger.error("SAM3 init failed")
        return
    
    # Run segmentation
    logger.info("Running segmentation...")
    segmentation = segmenter.segment(image)
    
    # Count classes
    logger.info(f"\nFinal class counts:")
    class_names = {0: "SIDEWALK", 1: "ROAD", 2: "CROSSWALK", 3: "CURB", 4: "OBSTACLE"}
    for cls in range(5):
        count = np.sum(segmentation == cls)
        logger.info(f"  {class_names[cls]}: {count}")
    
    # Visualize
    h, w = segmentation.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    colors = {
        0: (0, 255, 0),      # SIDEWALK = Green
        1: (255, 0, 0),      # ROAD = Blue
        2: (0, 255, 255),    # CROSSWALK = Yellow
        3: (0, 165, 255),    # CURB = Orange
        4: (0, 0, 255),      # OBSTACLE = Red
    }
    for cls, color in colors.items():
        vis[segmentation == cls] = color
    
    # Save
    output_path = image_path.replace('.jpg', '_segmented.jpg')
    combined = np.hstack([image, vis])
    cv2.imwrite(output_path, combined)
    logger.info(f"Saved: {output_path}")
    
    # Show
    cv2.imshow("Original | Segmentation", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    asyncio.run(main())