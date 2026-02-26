from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='lidar_euclidean_cluster',
            executable='lidar_euclidean_cluster_node',
            name='lidar_euclidean_cluster_node',
            output='screen',
            parameters=[{
                # Topic parameters
                'input_topic': '/ground_segmentation/nonground',
                'output_topic': '/cluster_points',
                'marker_topic': '/cluster_markers',
                
                # Clustering parameters (optimized for very close points and person detection)
                'cluster_tolerance': 0.2,  # Very tight tolerance for close points - prevents merging nearby objects while keeping person clusters intact
                'min_cluster_size': 20,  # Balanced: filters noise but still detects people (20-30 points for person)
                'max_cluster_size': 3000,  # Larger max for indoor scenes with walls and large objects
                'dbscan': False,  # Use DBSCAN instead of Euclidean clustering (false = Euclidean, true = DBSCAN)
                
                # Visualization and debugging
                'publish_markers': True,
                'verbose': True,  # Enable verbose for debugging
            }],
        ),
    ])
