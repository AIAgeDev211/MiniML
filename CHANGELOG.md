# Changelog

All notable changes to this project will be documented in this file.

## [1.2.0] - 2026-02-01
### Added
- **Adaptive Clustering**: New `clustering_algorithm` parameter supporting `dbscan`, `euclidean`, and `adaptive` modes.
- **Density-Aware Adaptation**: In `adaptive` mode, the detector automatically relaxes clustering parameters (epsilon and min_points) when point cloud density is low (e.g., due to SPR filtering).
- **Euclidean Clustering**: Integrated standard PCL Euclidean clustering as a lightweight alternative to DBSCAN.
- **SPR Pipeline Integration**: Updated launch files to support the `use_spr` toggle and intelligent topic remapping.

### Changed
- **Performance Optimization**: Disabled redundant internal downsampling (`pre_split_voxel_size: 0.0`) in favor of upstream calibration filtering.
- **Parameter Defaults**: Updated `dbscan_config.yaml` to default to `adaptive` clustering and optimized settings.
