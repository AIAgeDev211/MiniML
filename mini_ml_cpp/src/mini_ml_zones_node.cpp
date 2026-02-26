#include <shared_mutex>
#include <chrono>
#include <limits>
#include <vector>
#include <utility>
#include <Eigen/Dense>

#include <rclcpp/rclcpp.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/polygon.hpp>
#include <zone_manager/msg/zone_array.hpp>

// define types
using PointType = pcl::PointXYZ;

// define the node class
class ZoneHandlerNode : public rclcpp::Node {
public:
    // node initialization using ROS 2 Node constructor
    ZoneHandlerNode() : Node("ml_cloud_exclusion_zone_node") {
        // read the name of the topic from ros parameters
        cloud_topic_ = this->declare_parameter<std::string>("cloud_topic", "/ground_segmentation/nonground");
        benchmark_mode_ = this->declare_parameter<bool>("benchmark_mode", false);

        // initialize the point cloud and zones subscribers
        cloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            cloud_topic_, rclcpp::QoS(1), std::bind(&ZoneHandlerNode::PointCloudCallback, this, std::placeholders::_1));
        zone_sub_ = this->create_subscription<zone_manager::msg::ZoneArray>(
            "/zones_raw", rclcpp::QoS(1), std::bind(&ZoneHandlerNode::zoneCallback, this, std::placeholders::_1));
        // initialize the publisher for update cloud visualizations
        cloud_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/metroml/zones_cloud", 1);
    }

private:
    // define a string for the cloud topic name
    std::string cloud_topic_;
    // define a boolean to check if the node is in benchmarking mode
    bool benchmark_mode_{false};
    // define the input point cloud and zones subscribers
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
    rclcpp::Subscription<zone_manager::msg::ZoneArray>::SharedPtr zone_sub_;
    // define the publisher for output point cloud
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;
    // define data structure required to save zone information
    std::vector<std::pair<Eigen::Vector4f, Eigen::Vector4f>> exclusion_zones_bounds_;
    std::shared_timed_mutex zones_mtx_;

    void zoneCallback(const zone_manager::msg::ZoneArray::SharedPtr msg) {
        std::unique_lock<std::shared_timed_mutex> lk(zones_mtx_);
        // clear the zones bounds
        exclusion_zones_bounds_.clear();
        // loop over the zones in the message
        for (const auto& zone : msg->zones) {
            // if the zone is not exclusion, just skip it
            if (zone.type.data != 2 || zone.polygon.points.empty()) continue;
            // define the min and max in x,y directions
            float min_x = std::numeric_limits<float>::max();
            float max_x = std::numeric_limits<float>::lowest();
            float min_y = std::numeric_limits<float>::max();
            float max_y = std::numeric_limits<float>::lowest();
            for (const auto& pt : zone.polygon.points) {
                // update the min and max over all points in the zones polygon
                min_x = std::min(min_x, static_cast<float>(pt.x));
                max_x = std::max(max_x, static_cast<float>(pt.x));
                min_y = std::min(min_y, static_cast<float>(pt.y));
                max_y = std::max(max_y, static_cast<float>(pt.y));
            }
            // add the min and max overall to the exclusion zones bounds
            Eigen::Vector4f min(min_x, min_y, -std::numeric_limits<float>::max(), 1.0);
            Eigen::Vector4f max(max_x, max_y, std::numeric_limits<float>::max(), 1.0);
            exclusion_zones_bounds_.emplace_back(min, max);
        }
        RCLCPP_INFO(this->get_logger(), "Finished zones callback");
    }

    // define callback method for handling preprocessing processes
    void PointCloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr cloud_msg) {
        // define time of the callback start
        auto start_time = std::chrono::steady_clock::now();
        // define an empty point cloud
        pcl::PointCloud<PointType>::Ptr cloud(new pcl::PointCloud<PointType>);
        // convert the ros message into a pcl point cloud
        pcl::fromROSMsg(*cloud_msg, *cloud);
        // return if the cloud is empty
        if (cloud->empty()) return;

        // copy zones under shared lock
        std::vector<std::pair<Eigen::Vector4f, Eigen::Vector4f>> zones_copy;
        {
          std::shared_lock<std::shared_timed_mutex> lk(zones_mtx_);
          zones_copy = exclusion_zones_bounds_;
        }
        // just publish the point cloud again if there is no zones
        if (zones_copy.empty()) {
          sensor_msgs::msg::PointCloud2 out;
          pcl::toROSMsg(*cloud, out);
          out.header = cloud_msg->header;
          cloud_pub_->publish(out);
          return;
        }
        // define the number of points and vector of whether to keep each point or not
        const size_t N = cloud->size();
        std::vector<uint8_t> keep(N, 1);

        // loop over each point in the point cloud and check if each point belongs to any exclusion point
        // OpenMP-friendly loop
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < static_cast<long>(N); ++i) {
          const auto &p = cloud->points[static_cast<size_t>(i)];
          for (const auto &zb : zones_copy) {
            const auto &mn = zb.first; const auto &mx = zb.second;
            if (p.x < mn.x() || p.x > mx.x()) continue;
            if (p.y >= mn.y() && p.y <= mx.y()) {
                keep[(size_t)i] = 0;
                break;
            }
          }
        }
        // create an empty point cloud and set the number of points to the number of points of the original point cloud
        pcl::PointCloud<PointType>::Ptr filtered(new pcl::PointCloud<PointType>);
        filtered->points.resize(N);
        // define an index to track the number of points kept
        size_t j = 0;
        // copy the coordinates of the point we want to keep
        for (size_t i = 0; i < N; ++i)
          if (keep[i]) filtered->points[j++] = cloud->points[i];
        // resize the number of points in the point cloud
        filtered->points.resize(j);
        filtered->width  = static_cast<uint32_t>(j);
        filtered->height = 1;
        filtered->is_dense = cloud->is_dense;
        // prepare the cloud for publishing
        sensor_msgs::msg::PointCloud2 out;
        pcl::toROSMsg(*filtered, out);
        out.header = cloud_msg->header;
        cloud_pub_->publish(out);

        if (benchmark_mode_) {
          auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start_time).count();
          RCLCPP_INFO(this->get_logger(), "Zones filtering: %lld ms, zones=%zu, in=%zu, out=%zu",
                        static_cast<long long>(ms), zones_copy.size(), N, filtered->size());
        }
    }
};

int main(int argc, char** argv) {
    // initialize ROS 2
    rclcpp::init(argc, argv);
    // create and spin the node
    auto node = std::make_shared<ZoneHandlerNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}