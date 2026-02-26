from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os
import uuid


def generate_launch_description():
    # Define the launch arguments
    sim_time_arg = DeclareLaunchArgument(
        'sim_time',
        default_value='false',
        description='Use simulation time'
    )

    cloud_topic_arg = DeclareLaunchArgument(
        'cloud_topic',
        default_value='/lidar_points',
        description='Input point cloud topic'
    )

    detection_cloud_topic_arg = DeclareLaunchArgument(
        'detection_cloud_topic',
        default_value='/ground_segmentation/nonground',
        description='Input point cloud topic for detection'
    )

    enable_tracking_arg = DeclareLaunchArgument(
        'enable_tracking',
        default_value='true',
        description='Enable tracking'
    )

    enable_prediction_arg = DeclareLaunchArgument(
        'enable_prediction',
        default_value='false',
        description='Enable prediction'
    )

    enable_rviz_arg = DeclareLaunchArgument(
        'enable_rviz',
        default_value='true',
        description='Enable RViz'
    )

    use_spr_arg = DeclareLaunchArgument(
        'use_spr',
        default_value='true',
        description='Enable Static Point Removal'
    )

    # Get the launch configuration values
    sim_time = LaunchConfiguration('sim_time')
    cloud_topic = LaunchConfiguration('cloud_topic')
    detection_cloud_topic = LaunchConfiguration('detection_cloud_topic')
    enable_tracking = LaunchConfiguration('enable_tracking')
    enable_prediction = LaunchConfiguration('enable_prediction')
    enable_rviz = LaunchConfiguration('enable_rviz')
    use_spr = LaunchConfiguration('use_spr')

    # Get package share directories
    patchworkpp_share_dir = get_package_share_directory('patchworkpp')
    mini_ml_share_dir = get_package_share_directory('mini_ml')
    mini_ml_cpp_share_dir = get_package_share_directory('mini_ml_cpp')
    preprocessing_share_dir = get_package_share_directory('preprocessing')
    object_tracker_share_dir = get_package_share_directory('object_tracker')

    # Static transform publisher
    static_transform_publisher = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='camera_to_lidar_tf',
        arguments=[
            '--x', '0.0',
            '--y', '0.0',
            '--z', '0.0',
            '--qx', '0.0',
            '--qy', '0.0',
            '--qz', '0.0',
            '--qw', '1.0',
            '--frame-id', 'map',
            '--child-frame-id', 'hesai_lidar',
        ],
    )

    # Preprocessing node
    preprocessing_node = Node(
        package='preprocessing',
        executable='preprocessing_node',
        name='preprocessing',
        output='log',
        parameters=[
            os.path.join(preprocessing_share_dir, 'config', 'params.yaml'),
            {'cloud_topic': cloud_topic}
        ]
    )

    # Ground segmentation node
    ground_segmentation_node = Node(
        package='patchworkpp',
        executable='calibration_node',
        name='ground_segmentation',
        output='log',
        parameters=[
            os.path.join(patchworkpp_share_dir, 'config', 'params.yaml'),
            {'cloud_topic': f'/metroml/processed_cloud'}
        ]
    )

    # Static Point Removal node
    spr_node = Node(
        package="static_point_removal_node",
        executable="static_point_removal_node",
        name="spr_node",
        output="screen",
        parameters=[
            {"input_topic": "/ground_segmentation/nonground"},
            {"output_topic": "/metroml/static_point_removal/output"},
            {"enabled": True},
        ],
        condition=IfCondition(use_spr)
    )

    # Zone processing node
    mini_ml_zones_node = Node(
        package='mini_ml_cpp',
        executable='mini_ml_zones_node',
        name='mini_ml_zones_node',
        output='screen',
        parameters=[
            {'cloud_topic': PythonExpression(["'/metroml/static_point_removal/output' if ", use_spr, " else '/ground_segmentation/nonground'"])}
        ]
    )

    # Mini ML CPP node
    mini_ml_cpp_node = Node(
        package='mini_ml_cpp',
        executable='mini_ml_cpp_node',
        name='ml_detector_node',
        output='screen',
        parameters=[
            os.path.join(mini_ml_cpp_share_dir, 'config', 'params_128.yaml'),
            {'input_topic': PythonExpression(["'/metroml/static_point_removal/output' if ", use_spr, " else '/ground_segmentation/nonground'"])}
        ]
    )

    collision_detector_node = Node(
        package='mini_ml',
        executable='ttc_node.py',
        name='collision_detector_node',
        output='screen'
    )

    # Tracking nodes
    tracking_group = GroupAction([
        Node(
            package='object_tracker',
            executable='object_tracker_node',
            name='ml_object_tracker_node',
            output='log',
            parameters=[
                os.path.join(object_tracker_share_dir, 'params', 'object_tracker.yml')
            ],
            remappings=[
                ('~/input', f'/metroml/detected_objects'),
                ('~/output', f'/metroml/tracked_objects')
            ]
        )
    ], condition=IfCondition(enable_tracking))

    passthrough_group = GroupAction([
        Node(
            package='object_tracker',
            executable='passthrough_node',
            name='ml_object_tracker_node',
            output='log',
            parameters=[
                os.path.join(object_tracker_share_dir, 'params', 'object_tracker.yml')
            ]
        )
    ], condition=UnlessCondition(enable_tracking))

    # Prediction node
    prediction_group = GroupAction([
        Node(
            package='object_tracker',
            executable='prediction_node',
            name='ml_prediction_node',
            output='log',
            parameters=[
                os.path.join(object_tracker_share_dir, 'params', 'object_tracker.yml')
            ]
        )
    ], condition=IfCondition(enable_prediction))

    # Visualizer node
    visualizer_node = Node(
        package='object_tracker',
        executable='visualizer_node',
        name='ml_object_visualization_node',
        output='log',
        parameters=[
            os.path.join(object_tracker_share_dir, 'params', 'object_tracker.yml')
        ]
    )

    # Zone statistics node
    """
    zone_statistics_node = Node(
        package='zone_manager',
        executable='zone_statistics_node.py',
        name='zone_statistics_node',
        output='log'
    )
    """

    rviz_node_group = GroupAction([
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz_mini_ml',
            output='screen',
            arguments=['-d', os.path.join(mini_ml_share_dir, 'config', 'demo.rviz')]
        )
    ], condition=IfCondition(enable_rviz))

    # Create and return the launch description
    return LaunchDescription([
        # Launch arguments
        sim_time_arg,
        cloud_topic_arg,
        detection_cloud_topic_arg,
        enable_tracking_arg,
        enable_prediction_arg,
        enable_rviz_arg,

        # Nodes
        static_transform_publisher,
        preprocessing_node,
        ground_segmentation_node,
        spr_node,
        mini_ml_zones_node,
        mini_ml_cpp_node,
        collision_detector_node,

        # Groups
        tracking_group,
        passthrough_group,
        prediction_group,

        # Visualizer
        visualizer_node,

        # Zone statistics
        # zone_statistics_node,

        # RViz
        rviz_node_group,
    ])