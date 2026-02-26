from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    """
    Launch file for Adaptive DBSCAN + rule-based detector pipeline:
    1. Preprocessing node: Filters and downsamples point cloud
    2. Ground segmentation node: Separates ground from obstacles and calibrates
    3. Adaptive DBSCAN detector (mini_ml_cpp): Clusters non-ground points and classifies objects
    4. Detected object visualizer: Visualizes detections in RViz
    """

    # =========================================================================
    # LAUNCH ARGUMENTS
    # =========================================================================
    sim_time_arg = DeclareLaunchArgument(
        "sim_time",
        default_value="false",
        description="Enable simulation time (use /clock topic)",
    )

    preprocessing_cloud_topic_arg = DeclareLaunchArgument(
        "preprocessing_cloud_topic",
        default_value="/lidar_points",
        description="Input topic for preprocessing node (raw LiDAR data)",
    )

    patchworkpp_cloud_topic_arg = DeclareLaunchArgument(
        "patchworkpp_cloud_topic",
        default_value="/metroml/processed_cloud",
        description="Input topic for ground segmentation (preprocessed point cloud)",
    )

    use_spr_arg = DeclareLaunchArgument(
        "use_spr",
        default_value="true",
        description="Enable Static Point Removal (requires static_point_removal_node package)",
    )

    # =========================================================================
    # CONFIGURATION FILE PATHS
    # =========================================================================
    preprocessing_params = PathJoinSubstitution(
        [FindPackageShare("preprocessing"), "config", "params.yaml"]
    )

    patchworkpp_params = PathJoinSubstitution(
        [FindPackageShare("patchworkpp"), "config", "params.yaml"]
    )

    mini_ml_cpp_params = PathJoinSubstitution(
        [FindPackageShare("mini_ml_cpp"), "config", "dbscan_config.yaml"]
    )

    # =========================================================================
    # NODES
    # =========================================================================

    # Node 1: Static Point Removal (SPR) - only if package is installed
    # Node 2: Preprocessing - cloud_topic from SPR when available, else raw input
    def create_spr_and_preprocessing(context):
        use_spr = context.launch_configurations.get("use_spr", "true").lower() == "true"
        preprocessing_topic = context.launch_configurations.get("preprocessing_cloud_topic", "/lidar_points")
        use_sim_time = context.launch_configurations.get("sim_time", "false").lower() == "true"

        actions = []
        if use_spr:
            try:
                get_package_share_directory("static_point_removal_node")
                actions.append(
                    Node(
                        package="static_point_removal_node",
                        executable="static_point_removal_node",
                        name="spr_node",
                        output="screen",
                        parameters=[
                            {"input_topic": preprocessing_topic},
                            {"output_topic": "/metroml/spr_filtered_cloud"},
                            {"bootstrap_frames": 150},
                            {"enabled": True},
                        ],
                    )
                )
                cloud_topic = "/metroml/spr_filtered_cloud"
            except Exception:
                cloud_topic = preprocessing_topic
        else:
            cloud_topic = preprocessing_topic

        actions.append(
            Node(
                package="preprocessing",
                executable="preprocessing_node",
                name="preprocessing",
                output="log",
                parameters=[
                    preprocessing_params,
                    {"cloud_topic": cloud_topic},
                    {"use_sim_time": use_sim_time},
                ],
            )
        )
        return actions

    spr_and_preprocessing = OpaqueFunction(function=create_spr_and_preprocessing)

    # Node 2: Ground Segmentation - Separates ground from obstacles and calibrates
    ground_segmentation_node = Node(
        package="patchworkpp",
        executable="calibration_node",
        name="ground_segmentation",
        output="screen",
        parameters=[
            patchworkpp_params,
            {"cloud_topic": LaunchConfiguration("patchworkpp_cloud_topic")},
            {"use_sim_time": LaunchConfiguration("sim_time")},
        ],
    )

    # Node 3: Adaptive DBSCAN detector (this mini_ml_cpp node)
    adaptive_dbscan_node = Node(
        package="mini_ml_cpp",
        executable="mini_ml_cpp_node",
        name="ml_detector_node",
        output="log",
        parameters=[
            mini_ml_cpp_params,
        ],
        remappings=[
            ("/ground_segmentation/nonground", "/ground_segmentation/nonground_downsampled"),
        ],
    )

    # Node 4: Detected Object Visualizer - Visualizes detected objects in RViz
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

    # =========================================================================
    # RETURN LAUNCH DESCRIPTION
    # =========================================================================
    return LaunchDescription(
        [
            # Launch arguments
            sim_time_arg,
            preprocessing_cloud_topic_arg,
            patchworkpp_cloud_topic_arg,
            use_spr_arg,
            # Nodes (SPR + preprocessing from OpaqueFunction so launch works without static_point_removal_node)
            spr_and_preprocessing,
            ground_segmentation_node,
            adaptive_dbscan_node,
            detected_object_visualizer_node,
        ]
    )

