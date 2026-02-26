#include "rclcpp/rclcpp.hpp"
#include "rclcpp/qos.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/common/common.h>
#include <geometry_msgs/msg/point.hpp>
#include <limits>
#include <vector>
#include <unordered_set>

using std::placeholders::_1;

class LidarEuclideanClusterNode : public rclcpp::Node
{
public:
  LidarEuclideanClusterNode()
  : Node("lidar_euclidean_cluster_node")
  {
    // -------------------- PARAMETERS --------------------
    this->declare_parameter("input_topic", "/ground_segmentation/nonground");
    this->declare_parameter("output_topic", "/cluster_points");
    this->declare_parameter("marker_topic", "/cluster_markers");
    this->declare_parameter("cluster_tolerance", 0.5);
    this->declare_parameter("min_cluster_size", 30);
    this->declare_parameter("max_cluster_size", 5000);
    this->declare_parameter("publish_markers", true);
    this->declare_parameter("verbose", false);
    this->declare_parameter("dbscan", false);  // Use DBSCAN instead of Euclidean clustering

    this->get_parameter("cluster_tolerance", cluster_tolerance_);
    this->get_parameter("min_cluster_size", min_cluster_size_);
    this->get_parameter("max_cluster_size", max_cluster_size_);
    this->get_parameter("input_topic", input_topic_);
    this->get_parameter("output_topic", output_topic_);
    this->get_parameter("marker_topic", marker_topic_);
    this->get_parameter("publish_markers", publish_markers_);
    this->get_parameter("verbose", verbose_);
    this->get_parameter("dbscan", use_dbscan_);

    // -------------------- SUBSCRIBER --------------------
    // Use SensorDataQoS for better real-time performance with sensor data
    sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
        input_topic_,
        rclcpp::SensorDataQoS().keep_last(10),
        std::bind(&LidarEuclideanClusterNode::pointCloudCallback, this, _1));

    // -------------------- PUBLISHERS --------------------
    pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(output_topic_, 10);
    if (publish_markers_)
    {
      marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(marker_topic_, 10);
    }

    RCLCPP_INFO(this->get_logger(), "Euclidean Cluster Node Started");
    RCLCPP_INFO(this->get_logger(), "  Input topic: %s", input_topic_.c_str());
    RCLCPP_INFO(this->get_logger(), "  Output topic: %s", output_topic_.c_str());
    if (publish_markers_)
    {
      RCLCPP_INFO(this->get_logger(), "  Marker topic: %s", marker_topic_.c_str());
    }
    RCLCPP_INFO(this->get_logger(), "  Clustering method: %s", use_dbscan_ ? "DBSCAN" : "Euclidean");
  }

private:

  // DBSCAN clustering implementation
  std::vector<pcl::PointIndices> dbscanClustering(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    pcl::search::KdTree<pcl::PointXYZ>::Ptr& tree,
    double eps,
    int min_pts)
  {
    std::vector<pcl::PointIndices> cluster_indices;
    const size_t num_points = cloud->points.size();
    
    // Point states: -1 = noise, 0 = unvisited, >0 = cluster ID
    std::vector<int> labels(num_points, 0);
    std::vector<bool> processed(num_points, false);
    int cluster_id = 1;
    
    // Helper function to get neighbors within eps distance
    auto getNeighbors = [&](int point_idx, std::vector<int>& neighbors) {
      neighbors.clear();
      std::vector<int> point_indices;
      std::vector<float> point_distances;
      
      if (tree->radiusSearch(cloud->points[point_idx], eps, point_indices, point_distances) > 0)
      {
        // Exclude the point itself
        for (size_t i = 0; i < point_indices.size(); ++i)
        {
          if (point_indices[i] != point_idx)
          {
            neighbors.push_back(point_indices[i]);
          }
        }
      }
    };
    
    // Process each point
    for (size_t i = 0; i < num_points; ++i)
    {
      if (processed[i])
        continue;
      
      processed[i] = true;
      
      std::vector<int> neighbors;
      getNeighbors(i, neighbors);
      
      // Check if core point (has at least min_pts neighbors)
      if (static_cast<int>(neighbors.size()) < min_pts)
      {
        labels[i] = -1;  // Mark as noise
        continue;
      }
      
      // Start a new cluster
      pcl::PointIndices cluster;
      cluster.indices.push_back(i);
      labels[i] = cluster_id;
      
      // Expand cluster using neighbors
      std::vector<int> seeds = neighbors;
      size_t seed_idx = 0;
      
      while (seed_idx < seeds.size())
      {
        int current_point = seeds[seed_idx];
        
        if (!processed[current_point])
        {
          processed[current_point] = true;
          std::vector<int> current_neighbors;
          getNeighbors(current_point, current_neighbors);
          
          // If current point is a core point, add its neighbors to seeds
          if (static_cast<int>(current_neighbors.size()) >= min_pts)
          {
            for (int neighbor : current_neighbors)
            {
              if (!processed[neighbor])
              {
                seeds.push_back(neighbor);
              }
            }
          }
        }
        
        // Add current point to cluster if not already assigned
        if (labels[current_point] == 0 || labels[current_point] == -1)
        {
          cluster.indices.push_back(current_point);
          labels[current_point] = cluster_id;
        }
        
        seed_idx++;
      }
      
      // Apply size constraints (same as Euclidean clustering)
      if (static_cast<int>(cluster.indices.size()) >= min_cluster_size_ &&
          static_cast<int>(cluster.indices.size()) <= max_cluster_size_)
      {
        cluster_indices.push_back(cluster);
        cluster_id++;
      }
      else
      {
        // Mark points as noise if cluster doesn't meet size requirements
        for (int idx : cluster.indices)
        {
          labels[idx] = -1;
        }
      }
    }
    
    return cluster_indices;
  }

  // Helper function to create wireframe bounding box marker
  visualization_msgs::msg::Marker createBoundingBoxMarker(
    const pcl::PointXYZ& min_pt, const pcl::PointXYZ& max_pt,
    const std::string& frame_id, const builtin_interfaces::msg::Time& stamp, int cluster_id)
  {
    visualization_msgs::msg::Marker bbox_marker;
    bbox_marker.header.frame_id = frame_id;
    bbox_marker.header.stamp = stamp;
    bbox_marker.ns = "cluster_bboxes";
    bbox_marker.id = cluster_id;
    bbox_marker.type = visualization_msgs::msg::Marker::LINE_LIST;
    bbox_marker.action = visualization_msgs::msg::Marker::ADD;
    bbox_marker.pose.orientation.w = 1.0;
    bbox_marker.scale.x = 0.05;  // Line width
    bbox_marker.color.r = 0.0;
    bbox_marker.color.g = 1.0;
    bbox_marker.color.b = 0.0;
    bbox_marker.color.a = 1.0;

    // Define the 8 vertices of the bounding box
    geometry_msgs::msg::Point vertices[8];
    vertices[0].x = min_pt.x; vertices[0].y = min_pt.y; vertices[0].z = min_pt.z;  // min-min-min
    vertices[1].x = max_pt.x; vertices[1].y = min_pt.y; vertices[1].z = min_pt.z;  // max-min-min
    vertices[2].x = max_pt.x; vertices[2].y = max_pt.y; vertices[2].z = min_pt.z;  // max-max-min
    vertices[3].x = min_pt.x; vertices[3].y = max_pt.y; vertices[3].z = min_pt.z;  // min-max-min
    vertices[4].x = min_pt.x; vertices[4].y = min_pt.y; vertices[4].z = max_pt.z;  // min-min-max
    vertices[5].x = max_pt.x; vertices[5].y = min_pt.y; vertices[5].z = max_pt.z;  // max-min-max
    vertices[6].x = max_pt.x; vertices[6].y = max_pt.y; vertices[6].z = max_pt.z;  // max-max-max
    vertices[7].x = min_pt.x; vertices[7].y = max_pt.y; vertices[7].z = max_pt.z;  // min-max-max

    // Draw 12 edges of the box (each edge connects two vertices)
    // Bottom face (z = min)
    bbox_marker.points.push_back(vertices[0]); bbox_marker.points.push_back(vertices[1]);  // edge 0-1
    bbox_marker.points.push_back(vertices[1]); bbox_marker.points.push_back(vertices[2]);  // edge 1-2
    bbox_marker.points.push_back(vertices[2]); bbox_marker.points.push_back(vertices[3]);  // edge 2-3
    bbox_marker.points.push_back(vertices[3]); bbox_marker.points.push_back(vertices[0]);  // edge 3-0
    // Top face (z = max)
    bbox_marker.points.push_back(vertices[4]); bbox_marker.points.push_back(vertices[5]);  // edge 4-5
    bbox_marker.points.push_back(vertices[5]); bbox_marker.points.push_back(vertices[6]);  // edge 5-6
    bbox_marker.points.push_back(vertices[6]); bbox_marker.points.push_back(vertices[7]);  // edge 6-7
    bbox_marker.points.push_back(vertices[7]); bbox_marker.points.push_back(vertices[4]);  // edge 7-4
    // Vertical edges connecting bottom to top
    bbox_marker.points.push_back(vertices[0]); bbox_marker.points.push_back(vertices[4]);  // edge 0-4
    bbox_marker.points.push_back(vertices[1]); bbox_marker.points.push_back(vertices[5]);  // edge 1-5
    bbox_marker.points.push_back(vertices[2]); bbox_marker.points.push_back(vertices[6]);  // edge 2-6
    bbox_marker.points.push_back(vertices[3]); bbox_marker.points.push_back(vertices[7]);  // edge 3-7

    return bbox_marker;
  }

  void pointCloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
  {
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::fromROSMsg(*msg, *cloud);

    if (verbose_)
    {
      RCLCPP_DEBUG(this->get_logger(), "Received cloud with %ld points", cloud->points.size());
    }

    if (cloud->empty())
    {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000, 
                          "Received empty cloud!");
      // Publish empty cloud to maintain pipeline
      sensor_msgs::msg::PointCloud2 output;
      output.header = msg->header;
      pub_->publish(output);
      
      // Delete all existing markers
      if (publish_markers_ && marker_pub_)
      {
        visualization_msgs::msg::MarkerArray delete_markers;
        for (int i = 1; i <= max_cluster_id_seen_; i++)
        {
          // Delete cluster center marker
          visualization_msgs::msg::Marker center_marker;
          center_marker.header.frame_id = msg->header.frame_id;
          center_marker.header.stamp = msg->header.stamp;
          center_marker.ns = "cluster_centers";
          center_marker.id = i;
          center_marker.action = visualization_msgs::msg::Marker::DELETE;
          delete_markers.markers.push_back(center_marker);
          
          // Delete bounding box marker
          visualization_msgs::msg::Marker bbox_marker;
          bbox_marker.header.frame_id = msg->header.frame_id;
          bbox_marker.header.stamp = msg->header.stamp;
          bbox_marker.ns = "cluster_bboxes";
          bbox_marker.id = i;
          bbox_marker.action = visualization_msgs::msg::Marker::DELETE;
          delete_markers.markers.push_back(bbox_marker);
        }
        marker_pub_->publish(delete_markers);
        max_cluster_id_seen_ = 0;  // Reset since all markers are deleted
      }
      return;
    }

    // KD-Tree (needed for both methods)
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
    tree->setInputCloud(cloud);

    // Clustering - choose method based on parameter
    std::vector<pcl::PointIndices> cluster_indices;
    if (use_dbscan_)
    {
      // DBSCAN clustering
      cluster_indices = dbscanClustering(cloud, tree, cluster_tolerance_, min_cluster_size_);
      
      if (verbose_)
      {
        RCLCPP_DEBUG(this->get_logger(), "DBSCAN clustering found %ld clusters", cluster_indices.size());
      }
    }
    else
    {
      // Euclidean clustering (default)
      pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
      ec.setClusterTolerance(cluster_tolerance_);
      ec.setMinClusterSize(min_cluster_size_);
      ec.setMaxClusterSize(max_cluster_size_);
      ec.setSearchMethod(tree);
      ec.setInputCloud(cloud);
      ec.extract(cluster_indices);
      
      if (verbose_)
      {
        RCLCPP_DEBUG(this->get_logger(), "Euclidean clustering found %ld clusters", cluster_indices.size());
      }
    }

    // Create output cloud with cluster IDs stored in intensity field
    pcl::PointCloud<pcl::PointXYZI>::Ptr clustered_cloud(new pcl::PointCloud<pcl::PointXYZI>);
    clustered_cloud->reserve(cloud->points.size());

    // Visualization markers (only allocate if needed)
    visualization_msgs::msg::MarkerArray marker_array;
    if (publish_markers_ && marker_pub_)
    {
      marker_array.markers.reserve(cluster_indices.size() * 2);  // Pre-allocate space
    }
    
    int cluster_id = 1;

    // Process each cluster - optimized single pass for both output and markers
    for (const auto& indices : cluster_indices)
    {
      if (indices.indices.empty())
      {
        cluster_id++;
        continue;
      }

      // Single-pass computation: compute centroid, min/max during point extraction
      double sum_x = 0.0, sum_y = 0.0, sum_z = 0.0;
      float min_x = std::numeric_limits<float>::max();
      float max_x = std::numeric_limits<float>::lowest();
      float min_y = std::numeric_limits<float>::max();
      float max_y = std::numeric_limits<float>::lowest();
      float min_z = std::numeric_limits<float>::max();
      float max_z = std::numeric_limits<float>::lowest();

      const float cluster_id_float = static_cast<float>(cluster_id);
      const size_t num_points = indices.indices.size();

      // Single loop: extract points, compute centroid, and find bounding box
      for (int index : indices.indices)
      {
        const auto& pt = cloud->points[index];
        
        // Add to output cloud
        pcl::PointXYZI pt_i;
        pt_i.x = pt.x;
        pt_i.y = pt.y;
        pt_i.z = pt.z;
        pt_i.intensity = cluster_id_float;
        clustered_cloud->points.push_back(pt_i);

        // Accumulate for centroid and bounding box (only if markers needed)
        if (publish_markers_ && marker_pub_)
        {
          sum_x += pt.x;
          sum_y += pt.y;
          sum_z += pt.z;
          
          if (pt.x < min_x) min_x = pt.x;
          if (pt.x > max_x) max_x = pt.x;
          if (pt.y < min_y) min_y = pt.y;
          if (pt.y > max_y) max_y = pt.y;
          if (pt.z < min_z) min_z = pt.z;
          if (pt.z > max_z) max_z = pt.z;
        }
      }

      // Create markers if needed (computed during single pass above)
      if (publish_markers_ && marker_pub_)
      {
        // Compute centroid
        const double centroid_x = sum_x / num_points;
        const double centroid_y = sum_y / num_points;
        const double centroid_z = sum_z / num_points;

        // Add marker for cluster center
        visualization_msgs::msg::Marker center_marker;
        center_marker.header.frame_id = msg->header.frame_id;
        center_marker.header.stamp = msg->header.stamp;
        center_marker.ns = "cluster_centers";
        center_marker.id = cluster_id;
        center_marker.type = visualization_msgs::msg::Marker::SPHERE;
        center_marker.action = visualization_msgs::msg::Marker::ADD;
        center_marker.pose.position.x = centroid_x;
        center_marker.pose.position.y = centroid_y;
        center_marker.pose.position.z = centroid_z;
        center_marker.pose.orientation.w = 1.0;
        center_marker.scale.x = 0.3;
        center_marker.scale.y = 0.3;
        center_marker.scale.z = 0.3;
        center_marker.color.r = 1.0;
        center_marker.color.g = 0.0;
        center_marker.color.b = 0.0;
        center_marker.color.a = 0.8;
        marker_array.markers.push_back(center_marker);

        // Add wireframe bounding box marker
        pcl::PointXYZ min_pt(min_x, min_y, min_z);
        pcl::PointXYZ max_pt(max_x, max_y, max_z);
        visualization_msgs::msg::Marker bbox_marker = createBoundingBoxMarker(
          min_pt, max_pt, msg->header.frame_id, msg->header.stamp, cluster_id);
        marker_array.markers.push_back(bbox_marker);
      }

      cluster_id++;
    }

    // Track the maximum cluster ID used (cluster_id is incremented after use, so subtract 1)
    int current_max_cluster_id = (cluster_id > 1) ? (cluster_id - 1) : 0;

    clustered_cloud->width = clustered_cloud->points.size();
    clustered_cloud->height = 1;
    clustered_cloud->is_dense = true;

    // Publish clustered cloud FIRST to minimize latency for downstream nodes
    sensor_msgs::msg::PointCloud2 output;
    pcl::toROSMsg(*clustered_cloud, output);
    output.header = msg->header;
    pub_->publish(output);
    
    if (verbose_)
    {
      RCLCPP_DEBUG(this->get_logger(), "Published clustered cloud with %ld points to %s",
                  clustered_cloud->points.size(), output_topic_.c_str());
    }

    // Publish visualization markers AFTER point cloud (markers are less critical)
    if (publish_markers_ && marker_pub_)
    {
      
      // Delete markers for clusters that no longer exist
      for (int i = current_max_cluster_id + 1; i <= max_cluster_id_seen_; i++)
      {
        // Delete cluster center marker
        visualization_msgs::msg::Marker center_marker;
        center_marker.header.frame_id = msg->header.frame_id;
        center_marker.header.stamp = msg->header.stamp;
        center_marker.ns = "cluster_centers";
        center_marker.id = i;
        center_marker.action = visualization_msgs::msg::Marker::DELETE;
        marker_array.markers.push_back(center_marker);
        
        // Delete bounding box marker
        visualization_msgs::msg::Marker bbox_marker;
        bbox_marker.header.frame_id = msg->header.frame_id;
        bbox_marker.header.stamp = msg->header.stamp;
        bbox_marker.ns = "cluster_bboxes";
        bbox_marker.id = i;
        bbox_marker.action = visualization_msgs::msg::Marker::DELETE;
        marker_array.markers.push_back(bbox_marker);
      }
      
      // Update maximum cluster ID seen
      max_cluster_id_seen_ = current_max_cluster_id;
      
      marker_pub_->publish(marker_array);
    }

    if (verbose_ || cluster_indices.size() > 0)
    {
      RCLCPP_INFO(this->get_logger(), "Clusters Found: %ld | Points: %ld",
                  cluster_indices.size(),
                  clustered_cloud->points.size());
    }
  }

  // ROS
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;

  // Params
  double cluster_tolerance_;
  int min_cluster_size_;
  int max_cluster_size_;
  std::string input_topic_;
  std::string output_topic_;
  std::string marker_topic_;
  bool publish_markers_;
  bool verbose_;
  bool use_dbscan_;
  
  // Track maximum cluster ID to delete old markers
  int max_cluster_id_seen_ = 0;
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<LidarEuclideanClusterNode>());
  rclcpp::shutdown();
  return 0;
}

