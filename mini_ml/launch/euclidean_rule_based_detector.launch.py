from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    """
    Launch file for Euclidean clustering + Rule-based detection pipeline:
    1. Preprocessing node: Filters and downsamples point cloud
    2. Ground segmentation node: Separates ground from obstacles and calibrates
    3. Euclidean clustering node: Clusters non-ground points
    4. Rule-based classifier node: Classifies clusters and publishes detections
    """
    
    # ============================================================================
    # LAUNCH ARGUMENTS - Can be overridden from command line
    # ============================================================================
    sim_time_arg = DeclareLaunchArgument(
        "sim_time",
        default_value="false",
        description="Enable simulation time (use /clock topic)"
    )
    
    preprocessing_cloud_topic_arg = DeclareLaunchArgument(
        "preprocessing_cloud_topic",
        default_value="/lidar_points",
        description="Input topic for preprocessing node (raw LiDAR data)"
    )
    
    patchworkpp_cloud_topic_arg = DeclareLaunchArgument(
        "patchworkpp_cloud_topic",
        default_value="/metroml/processed_cloud",
        description="Input topic for ground segmentation (preprocessed point cloud)"
    )

    # ============================================================================
    # CONFIGURATION FILE PATHS
    # ============================================================================
    preprocessing_params = PathJoinSubstitution([
        FindPackageShare("preprocessing"), "config", "params.yaml"
    ])
    
    patchworkpp_params = PathJoinSubstitution([
        FindPackageShare("patchworkpp"), "config", "params.yaml"
    ])

    # ============================================================================
    # NODES
    # ============================================================================
    
    # Node 1: Preprocessing - Filters and downsamples point cloud
    preprocessing_node = Node(
        package="preprocessing",
        executable="preprocessing_node",
        name="preprocessing",
        output="log",
        parameters=[
            preprocessing_params,  # Load from config file
            {"cloud_topic": LaunchConfiguration("preprocessing_cloud_topic")},
            {"use_sim_time": LaunchConfiguration("sim_time")},
        ],
    )

    # Node 2: Ground Segmentation - Separates ground from obstacles and calibrates
    ground_segmentation_node = Node(
        package="patchworkpp",
        executable="calibration_node",
        name="ground_segmentation",
        output="screen",
        parameters=[
            patchworkpp_params,  # Load from config file
            {"cloud_topic": LaunchConfiguration("patchworkpp_cloud_topic")},
            {"use_sim_time": LaunchConfiguration("sim_time")},
        ],
    )

    # Node 3: Euclidean Clustering - Clusters non-ground points
    clustering_node = Node(
        package="lidar_euclidean_cluster",
        executable="lidar_euclidean_cluster_node",
        name="lidar_euclidean_cluster_node",
        output="log",
        parameters=[
            {"input_topic": "/ground_segmentation/nonground"},
            {"output_topic": "/cluster_points"},
            {"marker_topic": "/cluster_markers"},
            {"cluster_tolerance": 0.2},
            {"min_cluster_size": 20},
            {"max_cluster_size": 3000},
            {"publish_markers": True},
            {"verbose": False},
            {"dbscan": False},
            {"use_sim_time": LaunchConfiguration("sim_time")},
        ],
    )

    # Node 4: Rule-Based Classifier - Classifies clusters and publishes detections
    classifier_node = Node(
        package="lidar_rule_based_classifier",
        executable="lidar_rule_based_classifier_node",
        name="lidar_rule_based_classifier_node",
        output="log",
        parameters=[
            {"cluster_points_topic": "/cluster_points"},
            {"cluster_markers_topic": "/cluster_markers"},
            {"cluster_classifier_marker_topic": "/cluster_classifier_marker"},
            {"detected_objects_topic": "/metroml/detected_objects"},
            {"max_detection_distance": 50.0},
            {"strict_distance_threshold": 30.0},
            {"detect_classes": ["person", "car"]},
            {"verbose": False},
            {"use_sim_time": LaunchConfiguration("sim_time")},
        ],
    )

    # Node 5: Detected Object Visualizer - Visualizes detected objects in RViz
    detected_object_visualizer_node = Node(
        package="lidar_rule_based_classifier",
        executable="detected_object_visualizer_node",
        name="detected_object_visualizer_node",
        output="log",
        parameters=[
            {"detections_topic": "/metroml/detected_objects"},
            {"marker_topic": "/detected_object_markers"},
            {"use_sim_time": LaunchConfiguration("sim_time")},
        ],
    )

    # ============================================================================
    # RETURN LAUNCH DESCRIPTION
    # ============================================================================
    return LaunchDescription([
        # Launch arguments
        sim_time_arg,
        preprocessing_cloud_topic_arg,
        patchworkpp_cloud_topic_arg,
        # Nodes
        preprocessing_node,
        ground_segmentation_node,
        clustering_node,
        classifier_node,
        detected_object_visualizer_node,
    ])

