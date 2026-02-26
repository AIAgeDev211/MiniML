#!/usr/bin/env python3
import json
import uuid
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import math
from std_msgs.msg import Header, String
from geometry_msgs.msg import Pose, Twist, Vector3, Point
from visualization_msgs.msg import Marker, MarkerArray
from metroml_msgs.msg import TrackedObjectArrayStamped, TrackedObject, DetectedObject
from unique_identifier_msgs.msg import UUID


class CollisionDetectorNode(Node):
    def __init__(self):
        super().__init__('collision_detector_node')
        
        # Retrieve the collision threshold parameter
        self.declare_parameter('collision_threshold', 5.0)
        self.collision_threshold = self.get_parameter('collision_threshold').get_parameter_value().double_value
        self.get_logger().info(f"Collision threshold set to: {self.collision_threshold:.2f} m")
        
        # Add verbosity parameter to control logging
        self.declare_parameter('verbose', False)
        self.verbose = self.get_parameter('verbose').get_parameter_value().bool_value
        
        # Set up QoS profile for publishers and subscribers
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # Set up the publishers
        self.ttc_out = self.create_publisher(String, '/metroml/ttc', qos_profile)
        self.marker_pub = self.create_publisher(MarkerArray, 'visualization_marker_array', qos_profile)
        
        # Subscribe to the tracked objects topic
        self.subscription = self.create_subscription(
            TrackedObjectArrayStamped,
            '/metroml/tracked_objects',
            self.collision_callback,
            qos_profile
        )
        self.get_logger().info("Collision detector node started, subscribing to /metroml/tracked_objects")
    
    def uuid_to_string(self, uuid_msg):
        """Convert ROS 2 UUID message to string"""
        try:
            # The UUID message contains a uint8[16] array
            uuid_bytes = bytes(uuid_msg.uuid)
            return str(uuid.UUID(bytes=uuid_bytes))
        except (ValueError, TypeError) as e:
            self.get_logger().warn(f"Failed to convert UUID: {e}")
            return "unknown"
    
    def collision_callback(self, msg):
        marker_array = MarkerArray()
        marker_id = 0

        # Clear previous markers if no objects
        if not msg.objects:
            # Send empty marker array to clear visualization
            self.marker_pub.publish(marker_array)
            return

        for obj in msg.objects:
            try:
                # Get object position and scale
                pos = obj.object.pose.position
                scale = obj.object.scale
                
                # Compute Euclidean distance from the lidar
                distance = math.sqrt(pos.x**2 + pos.y**2 + pos.z**2)
                
                # Avoid division by zero
                if distance == 0:
                    continue
                
                # Approximate effective collision radius
                effective_radius = 0.5 * max(scale.x, scale.y)
                collision_distance = distance - effective_radius
                
                # Calculate effective speed using the projection of velocity along the object's position vector
                vel = obj.twist.linear
                dot_product = pos.x * vel.x + pos.y * vel.y + pos.z * vel.z
                effective_speed = 0.0
                if distance > 0 and dot_product < 0:
                    effective_speed = -dot_product / distance
                
                # Compute time to collision if the object is approaching the lidar
                time_to_collision = float('inf')
                if effective_speed > 0:
                    time_to_collision = collision_distance / effective_speed
                
                # Determine if a collision is imminent based on the collision_threshold parameter
                will_collide = collision_distance <= self.collision_threshold
                
                # Publish TTC information
                ttc_msg = String()
                obj_uuid = self.uuid_to_string(obj.id)
                
                ttc_msg.data = json.dumps({
                    "id": obj_uuid,
                    "will_collide": will_collide,
                    "ttc": time_to_collision if time_to_collision != float('inf') else None,
                    "distance": distance,
                    "effective_speed": effective_speed
                })
                self.ttc_out.publish(ttc_msg)
                
                # Log computed values (only if verbose mode is enabled)
                if self.verbose:
                    self.get_logger().info(f"Object ID: {obj_uuid}")
                    self.get_logger().info(f"Distance from lidar: {distance:.2f} m")
                    self.get_logger().info(f"Effective speed toward lidar: {effective_speed:.2f} m/s")
                    if time_to_collision != float('inf'):
                        self.get_logger().info(f"Predicted time to collision: {time_to_collision:.2f} s")
                    else:
                        self.get_logger().info("Predicted time to collision: N/A (object not approaching)")
                    self.get_logger().info(f"Collision imminent (within threshold {self.collision_threshold:.2f} m): {'YES' if will_collide else 'NO'}")
                    self.get_logger().info("-----------------------------------------------------")
                
                # ---------------------------
                # Create an arrow marker showing the direction toward the lidar
                arrow_marker = Marker()
                arrow_marker.header = msg.header
                arrow_marker.ns = "collision_arrows"
                arrow_marker.id = marker_id
                marker_id += 1
                arrow_marker.type = Marker.ARROW
                arrow_marker.action = Marker.ADD
                
                duration = Duration(seconds=0, nanoseconds=500000000)  # 0.5 seconds
                arrow_marker.lifetime = duration.to_msg()
                
                # Define the arrow from the object's position to the origin (0,0,0)
                start = Point(x=pos.x, y=pos.y, z=pos.z)
                end = Point(x=0.0, y=0.0, z=0.0)
                arrow_marker.points = [start, end]
                
                # Set the arrow dimensions: scale.x = shaft diameter, scale.y = head diameter, scale.z = head length
                arrow_marker.scale.x = 0.1  
                arrow_marker.scale.y = 0.2  
                arrow_marker.scale.z = 0.2  
                
                # Color the arrow red if collision is imminent, else green
                arrow_marker.color.r = 1.0 if will_collide else 0.0
                arrow_marker.color.g = 0.0 if will_collide else 1.0
                arrow_marker.color.b = 0.0
                arrow_marker.color.a = 1.0
                marker_array.markers.append(arrow_marker)

                # ---------------------------
                # Create a text marker for displaying TTC and distance
                text_marker = Marker()
                text_marker.header = msg.header
                text_marker.ns = "collision_text"
                text_marker.id = marker_id
                marker_id += 1
                text_marker.type = Marker.TEXT_VIEW_FACING
                text_marker.action = Marker.ADD
                text_marker.lifetime = duration.to_msg()
                
                # Position the text marker slightly above the object
                text_marker.pose.position.x = pos.x
                text_marker.pose.position.y = pos.y
                text_marker.pose.position.z = pos.z + 1.0
                text_marker.pose.orientation.w = 1.0
                text_marker.scale.z = 0.5  # text height
                text_marker.color.r = 1.0 if will_collide else 0.0
                text_marker.color.g = 0.0 if will_collide else 1.0
                text_marker.color.b = 0.0
                text_marker.color.a = 1.0
                
                if time_to_collision != float('inf'):
                    text_marker.text = f"TTC: {time_to_collision:.2f}s, Dist: {distance:.2f}m"
                else:
                    text_marker.text = f"TTC: N/A, Dist: {distance:.2f}m"
                marker_array.markers.append(text_marker)
                
            except Exception as e:
                self.get_logger().error(f"Error processing object: {e}")
                continue
        
        self.marker_pub.publish(marker_array)

def main(args=None):
    rclpy.init(args=args)
    node = CollisionDetectorNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()