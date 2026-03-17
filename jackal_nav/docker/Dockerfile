FROM ros:noetic-ros-base

# Install move_base and dependencies
RUN apt-get update && apt-get install -y \
    ros-noetic-move-base \
    ros-noetic-dwa-local-planner \
    ros-noetic-costmap-2d \
    ros-noetic-nav-core \
    ros-noetic-navfn \
    ros-noetic-base-local-planner \
    ros-noetic-tf2-ros \
    ros-noetic-tf2-geometry-msgs \
    ros-noetic-geometry-msgs \
    ros-noetic-sensor-msgs \
    ros-noetic-nav-msgs \
    ros-noetic-rosbridge-suite \
    ros-noetic-cv-bridge \
    ros-noetic-rviz \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies for ROS bridge and rosbag extraction
RUN pip3 install websockets opencv-python

# Create workspace
RUN mkdir -p /catkin_ws/src
WORKDIR /catkin_ws

# Source ROS on shell startup
RUN echo "source /opt/ros/noetic/setup.bash" >> ~/.bashrc

# Entry point
COPY docker_entrypoint.sh /docker_entrypoint.sh
RUN chmod +x /docker_entrypoint.sh

ENTRYPOINT ["/docker_entrypoint.sh"]
CMD ["bash"]
