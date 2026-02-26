// Simple helper node to visualize DetectedObjectArrayStamped messages
// as visualization_msgs/MarkerArray in RViz2.
//
// It subscribes to:
//   - metroml_msgs/msg/DetectedObjectArrayStamped (default: /metroml/detected_objects)
// and publishes:
//   - visualization_msgs/msg/MarkerArray (default: /detected_object_markers)
//
// Each DetectedObject is rendered as a colored cube whose pose/scale come
// directly from the DetectedObject message. Color is chosen from the label.

#include "rclcpp/rclcpp.hpp"
#include "visualization_msgs/msg/marker_array.hpp"
#include "metroml_msgs/msg/detected_object_array_stamped.hpp"

class DetectedObjectVisualizerNode : public rclcpp::Node
{
public:
  DetectedObjectVisualizerNode()
  : rclcpp::Node("detected_object_visualizer_node")
  {
    // Parameters for topics so they can be overridden from launch files.
    detections_topic_ = this->declare_parameter<std::string>(
      "detections_topic", "/metroml/detected_objects");
    marker_topic_ = this->declare_parameter<std::string>(
      "marker_topic", "/detected_object_markers");

    // Subscriber: array of detected objects (rule-based or ML).
    detections_sub_ = this->create_subscription<metroml_msgs::msg::DetectedObjectArrayStamped>(
      detections_topic_, rclcpp::QoS(10),
      std::bind(&DetectedObjectVisualizerNode::detectionsCallback, this, std::placeholders::_1));

    // Publisher: MarkerArray for RViz.
    markers_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
      marker_topic_, rclcpp::QoS(10));

    RCLCPP_INFO(
      this->get_logger(),
      "DetectedObjectVisualizerNode started. Subscribing to '%s', publishing markers to '%s'.",
      detections_topic_.c_str(), marker_topic_.c_str());
  }

private:
  void detectionsCallback(
    const metroml_msgs::msg::DetectedObjectArrayStamped::SharedPtr msg)
  {
    visualization_msgs::msg::MarkerArray marker_array;

    // First, send a DELETEALL marker to clear any old markers in RViz.
    {
      visualization_msgs::msg::Marker del;
      del.header = msg->header;
      del.ns = "detected_objects";
      del.id = 0;
      del.action = visualization_msgs::msg::Marker::DELETEALL;
      marker_array.markers.push_back(del);
    }

    int id = 0;
    for (const auto &det : msg->objects) {
      visualization_msgs::msg::Marker cube;
      cube.header = msg->header;
      cube.ns     = "detected_objects";
      cube.id     = ++id;
      cube.type   = visualization_msgs::msg::Marker::CUBE;
      cube.action = visualization_msgs::msg::Marker::ADD;

      // Pose and size come directly from DetectedObject.
      cube.pose  = det.pose;
      cube.scale = det.scale;

      // Use confidence to drive alpha, but keep a minimum visibility.
      const float alpha = std::max(det.confidence_score, 0.3f);
      cube.color.a = alpha;

      // Simple color scheme by coarse label.
      switch (det.label) {
        case metroml_msgs::msg::DetectedObject::PEDESTRIAN:
          cube.color.r = 1.0f; cube.color.g = 0.0f; cube.color.b = 0.0f;
          break;
        case metroml_msgs::msg::DetectedObject::CAR:
          cube.color.r = 0.0f; cube.color.g = 0.0f; cube.color.b = 1.0f;
          break;
        case metroml_msgs::msg::DetectedObject::CYCLIST:
          cube.color.r = 0.0f; cube.color.g = 1.0f; cube.color.b = 0.0f;
          break;
        case metroml_msgs::msg::DetectedObject::TRAIN:
          cube.color.r = 0.5f; cube.color.g = 0.5f; cube.color.b = 0.5f;
          break;
        default:
          cube.color.r = 1.0f; cube.color.g = 1.0f; cube.color.b = 1.0f;
          break;
      }

      marker_array.markers.push_back(cube);
    }

    markers_pub_->publish(marker_array);
  }

  // Parameters
  std::string detections_topic_;
  std::string marker_topic_;

  // ROS interfaces
  rclcpp::Subscription<metroml_msgs::msg::DetectedObjectArrayStamped>::SharedPtr detections_sub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr markers_pub_;
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<DetectedObjectVisualizerNode>());
  rclcpp::shutdown();
  return 0;
}

