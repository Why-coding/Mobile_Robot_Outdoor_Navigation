# Mobile Robot Outdoor Navigation

A cloud-based outdoor navigation system for the Clearpath Jackal robot, leveraging smartphone-based sensing, Google Maps API, and deep learning-based terrain perception.

## Repository Structure
```
Outdoor_nav/
├── jackal_nav/
│   ├── docker/          # Docker setup for containerized deployment
│   ├── ros_config/      # ROS parameter and configuration files
│   └── scripts/
│       ├── mobile_navigation_server.py   # Main navigation stack (runs on server/cloud)
│       ├── velocity_receiver.py          # Runs on robot, subscribes and publishes cmd_vel
│       ├── diagnose_movebase.py          # Diagnostics for move_base
│       ├── debug_navigation.py           # Navigation debugging utilities
│       ├── debug_movebase.py             # move_base debugging utilities
│       └── check_threads_gpu.py          # GPU and thread diagnostics
├── sam3/                # Terrain perception using SAM3
└── Depth-Anything-V2/  # Monocular depth estimation (git submodule)
```

## Components

### Navigation Server (`mobile_navigation_server.py`)
The main navigation stack that runs on the server or cloud side. Handles route planning using the Google Maps API, processes depth and terrain perception, and sends velocity commands to the robot.

### Velocity Receiver (`velocity_receiver.py`)
Runs onboard the robot. Receives velocity commands from the navigation server and publishes them to the `/cmd_vel` topic to drive the Jackal.

### Configuration (`ros_config/`)
Contains all ROS parameter files (`.yaml`) and launch configurations for the navigation stack.

### Docker (`docker/`)
Dockerfiles and compose configurations for containerized deployment of the navigation server.

### Depth-Anything-V2 (Submodule)
Monocular depth estimation module. Clone with submodules:
```bash
git clone --recurse-submodules https://github.com/Why-coding/Mobile_Robot_Outdoor_Navigation.git
```

## Setup

### Prerequisites
- ROS (via Docker recommended)
- Python 3.12+
- CUDA-capable GPU
- Google Maps API key

### Installation
```bash
# Clone the repo with submodules
git clone --recurse-submodules https://github.com/Why-coding/Mobile_Robot_Outdoor_Navigation.git
cd Mobile_Robot_Outdoor_Navigation

# Build Docker container
cd jackal_nav/docker
docker compose up --build
```

### Running

**On the server:**
```bash
python3 jackal_nav/scripts/mobile_navigation_server.py --auto-start
```

**On the robot:**
```bash
python3 jackal_nav/scripts/velocity_receiver.py --server_ip
```

## Robot Platform
- **Robot:** Clearpath Jackal
- **Sensing:** Smartphone-based (GPS, IMU, Camera)
- **Perception:** SAM3 + Depth-Anything-V2

