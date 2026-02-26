## Install Requirements
```bash
sudo apt-get update
sudo apt-get upgrade
sudo apt install ros-$ROS_DISTRO-tf-transformations
```

### Python Install Requirements
can be installed using the requirements.txt in the package home directory using the following command:
```bash
pip install -r requirements.txt
```

## Build Instructions
```bash
source /opt/ros/$ROS_DISTRO/setup.bash
colcon build --packages-select metroml_msgs --symlink-install --cmake-clean-cache --cmake-args -DCMAKE_BUILD_TYPE=Release
colcon build --packages-select mini_ml mini_ml_cpp --symlink-install --cmake-clean-cache --cmake-args -DCMAKE_BUILD_TYPE=Release
```

## Features
- **Adaptive DBSCAN**: Range-based clustering (Near vs. Far) to handle varying LiDAR point densities.
- **Adaptive Clustering Logic**: Automatically adjusts detection sensitivity (epsilon and min_points) based on point cloud density. This is particularly useful when used with Static Point Removal (SPR) which can significantly reduce point density.
- **Multiple Clustering Algorithms**: Support for standard DBSCAN, Euclidean clustering, and Adaptive mode.
- **Blob Detection**: Support for unknown objects (Label 255) with configurable color and alpha.
- **Latency Control**: Optimized processing queue (size 1) and worker thread management to minimize visual lag.
- **Optimized Pipeline**: Integrated with Static Point Removal (SPR) and downsampled ground segmentation for high-performance tracking.
- **Launch Toggles**: Easily enable/disable SPR and choose clustering methods via launch arguments and runtime parameters.