/**
 * @file ml_detector_node.cpp
 * @brief Adaptive DBSCAN clustering with zero-lag marker updates
 * 
 * Key improvement: Markers are placed exactly at detection positions with no
 * smoothing or prediction delay. Only uses tracking for stable marker IDs.
 */

 #include <rclcpp/rclcpp.hpp>
 #include <sensor_msgs/msg/point_cloud2.hpp>
 #include <visualization_msgs/msg/marker_array.hpp>
 #include <metroml_msgs/msg/detected_object.hpp>
 #include <metroml_msgs/msg/detected_object_array_stamped.hpp>
 #include <geometry_msgs/msg/point.hpp>
 
 #include <pcl/point_types.h>
 #include <pcl/filters/passthrough.h>
 #include <pcl/filters/voxel_grid.h>
 #include <pcl/common/centroid.h>
 #include <pcl/search/kdtree.h>
 #include <pcl/segmentation/extract_clusters.h>
 #include <pcl_conversions/pcl_conversions.h>
 #include <builtin_interfaces/msg/duration.hpp>
 
 #include <Eigen/Dense>
 
 #include <algorithm>
 #include <atomic>
 #include <chrono>
 #include <condition_variable>
 #include <cmath>
 #include <deque>
 #include <future>
 #include <limits>
 #include <memory>
 #include <mutex>
 #include <queue>
 #include <sstream>
 #include <string>
 #include <thread>
 #include <unordered_map>
 #include <unordered_set>
 #include <vector>
 #include <cstdlib>
 #include <cctype>
 
 using namespace std::chrono_literals;
 
 using PointT      = pcl::PointXYZI;
 using PointCloudT = pcl::PointCloud<PointT>;
 
 // ============================================================================
 // Utility functions
 // ============================================================================
 
 static inline bool getEnvBool(const char *name, bool fallback)
 {
   const char *v = std::getenv(name);
   if (!v) return fallback;
   std::string s(v);
   std::transform(s.begin(), s.end(), s.begin(), ::tolower);
   if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
   if (s == "0" || s == "false" || s == "no" || s == "off") return false;
   return fallback;
 }
 
 static inline double getEnvDouble(const char *name, double fallback)
 {
   const char *v = std::getenv(name);
   if (!v) return fallback;
   try {
     return std::stod(v);
   } catch (...) {
     return fallback;
   }
 }
 
 static inline builtin_interfaces::msg::Duration seconds_to_duration(double s)
 {
   builtin_interfaces::msg::Duration d;
   if (s < 0) { d.sec = 0; d.nanosec = 0; return d; }
   d.sec = static_cast<int32_t>(std::floor(s));
   d.nanosec = static_cast<uint32_t>((s - std::floor(s)) * 1e9);
   return d;
 }
 
 // ============================================================================
 // Data structures
 // ============================================================================
 
 struct ClassificationResult {
   std::string label;
   float confidence;
 };
 
 struct OrientedBBox2D {
   float center_x{}, center_y{}, center_z{};
   float yaw{};
   float length{}, width{}, height{};
 };
 
 /**
  * @brief Detection represents a single cluster detection with assigned track ID
  */
 struct Detection {
   int track_id{-1};       // Assigned track ID for marker consistency
   OrientedBBox2D bbox;
   std::string label;
   float confidence;
 };
 
 /**
  * @brief TrackInfo stores minimal info for ID assignment (no position smoothing)
  */
 struct TrackInfo {
   int id{-1};
   std::string label;
   float last_x{}, last_y{};  // Only for association, NOT for marker position
   int missed_frames{0};
 };
 
 // ============================================================================
 // Main Node Class
 // ============================================================================
 
 class AdaptiveDBSCANNode : public rclcpp::Node {
 public:
   AdaptiveDBSCANNode() : Node("ml_detector_node")
   {
     loadParameters();
     initializePublishers();
     initializeSubscriber();
     setupParameterCallback();
     startWorkers();
   }
 
   ~AdaptiveDBSCANNode() override { stopWorkers(); }
 
 private:
   // -------- ROS 2 interfaces ------------------------------------------------
   rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
   rclcpp::Publisher<metroml_msgs::msg::DetectedObjectArrayStamped>::SharedPtr detections_pub_;
   rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr debug_markers_pub_;
   rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr point_cloud_pub_;
   rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr segmented_cloud_pub_;
   rclcpp::TimerBase::SharedPtr metrics_timer_;
   OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;
 
   // -------- Clustering algorithm parameters ---------------------------------
   std::string clustering_algorithm_{"adaptive"};
   double adaptive_threshold_{500.0};
   double adaptive_epsilon_multiplier_{1.25};
   double adaptive_min_points_multiplier_{0.5};
 
   // -------- Topic parameters ------------------------------------------------
   std::string input_topic_{"/ground_segmentation/nonground"};
   std::string output_topic_{"/metroml/detected_objects"};
   std::string out_cloud_topic_{"/metroml/source_cloud"};
   bool use_pass_through_{true};
   bool benchmark_mode_{false};
 
   // -------- Visualization parameters ----------------------------------------
   bool publish_markers_{true};
   bool publish_debug_markers_{false};
   bool publish_text_markers_{false};
   bool disable_debug_markers_{false};
   bool disable_visualization_markers_{false};
   int  marker_stride_{1};
   size_t frame_counter_{0};
   bool enable_blob_detection_{getEnvBool("ENABLE_BLOB_DETECTION", false)};
   double blob_color_r_{getEnvDouble("BLOB_COLOR_R", 0.0)};
   double blob_color_g_{getEnvDouble("BLOB_COLOR_G", 0.0)};
   double blob_color_b_{getEnvDouble("BLOB_COLOR_B", 0.0)};
   double blob_color_a_{getEnvDouble("BLOB_COLOR_A", 1.0)};
 
   // -------- Processing parameters -------------------------------------------
   double pre_split_voxel_size_{0.05};
   double near_dbscan_epsilon_tuned_{0.4};
   double far_dbscan_epsilon_tuned_{1.2};
   int    far_dbscan_min_points_tuned_{6};
   size_t max_processing_queue_size_{1};
   size_t num_worker_threads_{0};
 
   // -------- Async controls --------------------------------------------------
   bool   enable_async_{true};
   bool   drop_oldest_on_full_{true};
   double metrics_period_{2.0};
 
   // -------- Pass-through filter limits --------------------------------------
   double pass_x_min_{-120.0}, pass_x_max_{120.0};
   double pass_y_min_{-120.0}, pass_y_max_{120.0};
   double pass_z_min_{-5.0},   pass_z_max_{5.0};
 
   // -------- Latency adaptation (more points => heavier downsample to keep lag stable)
   int latency_adapt_point_threshold_{50000};
   int latency_adapt_target_points_{32000};

   // -------- Near/far split parameters ---------------------------------------
   double near_range_{60.0};
   double near_voxel_size_{0.065};
   double far_voxel_size_{0.075};
 
   // -------- DBSCAN parameters -----------------------------------------------
   double near_dbscan_epsilon_{0.5};
   int    near_dbscan_min_points_{5};
   double far_dbscan_epsilon_{1.0};
   int    far_dbscan_min_points_{5};
   double reflectivity_diff_{9999.0};
   int    cluster_max_size_{10000};
 
   // -------- Classifier parameters -------------------------------------------
   double max_ground_clearance_{0.30};
   double max_detection_distance_person_{50.0};
   double strict_distance_threshold_person_{30.0};
   bool   verbose_person_classifier_{false};
 
   // -------- Class enable flags ----------------------------------------------
   bool enable_car_{true}, enable_pedestrian_{true}, enable_truck_{true},
        enable_bicycle_{true}, enable_motorcycle_{true},
        enable_semi_truck_{true}, enable_bus_{true}, enable_train_{true};
   std::vector<std::string> detection_classes_;
 
   // -------- Async processing state ------------------------------------------
   std::mutex q_mtx_;
   std::condition_variable q_cv_;
   std::deque<sensor_msgs::msg::PointCloud2::ConstSharedPtr> queue_;
   std::vector<std::thread> workers_;
   std::atomic<bool> stop_{false};
   std::atomic<size_t> q_high_watermark_{0};
   std::atomic<uint64_t> frames_processed_{0};
   bool enable_parallel_processing_{false};
 
   // ==========================================================================
   // MARKER ID TRACKING - Only for consistent IDs, NO position smoothing
   // ==========================================================================
   std::mutex tracker_mtx_;
   std::unordered_map<int, TrackInfo> tracks_;
   std::unordered_set<int> previous_marker_ids_;
   int next_track_id_{1};
 
   // Association threshold for ID matching only
   double tracking_association_threshold_{3.0};
   int max_missed_frames_{3};
 
   // ==========================================================================
   // Parameter loading
   // ==========================================================================
 
   void loadParameters()
   {
     input_topic_  = declare_parameter<std::string>("input_topic", input_topic_);
     output_topic_ = declare_parameter<std::string>("output_topic", output_topic_);
     out_cloud_topic_ = declare_parameter<std::string>("out_cloud_topic", out_cloud_topic_);
 
     benchmark_mode_ = declare_parameter<bool>("benchmark_mode", benchmark_mode_);
     clustering_algorithm_ = declare_parameter<std::string>("clustering_algorithm", clustering_algorithm_);
     adaptive_threshold_ = declare_parameter<double>("adaptive_threshold", adaptive_threshold_);
     adaptive_epsilon_multiplier_ = declare_parameter<double>("adaptive_epsilon_multiplier", adaptive_epsilon_multiplier_);
     adaptive_min_points_multiplier_ = declare_parameter<double>("adaptive_min_points_multiplier", adaptive_min_points_multiplier_);
 
     publish_markers_ = declare_parameter<bool>("publish_markers", publish_markers_);
     publish_debug_markers_ = declare_parameter<bool>("publish_debug_markers", publish_debug_markers_);
     publish_text_markers_ = declare_parameter<bool>("publish_text_markers", publish_text_markers_);
     disable_debug_markers_ = declare_parameter<bool>("disable_debug_markers", disable_debug_markers_);
     disable_visualization_markers_ = declare_parameter<bool>("disable_visualization_markers", disable_visualization_markers_);
     marker_stride_ = declare_parameter<int>("marker_stride", marker_stride_);
     enable_blob_detection_ = declare_parameter<bool>("enable_blob_detection", enable_blob_detection_);
     blob_color_r_ = declare_parameter<double>("blob_color_r", blob_color_r_);
     blob_color_g_ = declare_parameter<double>("blob_color_g", blob_color_g_);
     blob_color_b_ = declare_parameter<double>("blob_color_b", blob_color_b_);
     blob_color_a_ = declare_parameter<double>("blob_color_a", blob_color_a_);
 
     pre_split_voxel_size_ = declare_parameter<double>("pre_split_voxel_size", pre_split_voxel_size_);
     near_dbscan_epsilon_tuned_ = declare_parameter<double>("near_dbscan_epsilon_tuned", near_dbscan_epsilon_tuned_);
     far_dbscan_epsilon_tuned_ = declare_parameter<double>("far_dbscan_epsilon_tuned", far_dbscan_epsilon_tuned_);
     far_dbscan_min_points_tuned_ = declare_parameter<int>("far_dbscan_min_points_tuned", far_dbscan_min_points_tuned_);
     max_processing_queue_size_ = static_cast<size_t>(declare_parameter<int>("max_processing_queue_size", static_cast<int>(max_processing_queue_size_)));
     num_worker_threads_ = static_cast<size_t>(declare_parameter<int>("num_worker_threads", static_cast<int>(num_worker_threads_)));
     enable_async_ = declare_parameter<bool>("enable_async", enable_async_);
     drop_oldest_on_full_ = declare_parameter<bool>("drop_oldest_on_full", drop_oldest_on_full_);
     metrics_period_ = declare_parameter<double>("metrics_period", metrics_period_);
 
     pass_x_min_ = declare_parameter<double>("pass_x_min", pass_x_min_);
     pass_x_max_ = declare_parameter<double>("pass_x_max", pass_x_max_);
     pass_y_min_ = declare_parameter<double>("pass_y_min", pass_y_min_);
     pass_y_max_ = declare_parameter<double>("pass_y_max", pass_y_max_);
     pass_z_min_ = declare_parameter<double>("pass_z_min", pass_z_min_);
     pass_z_max_ = declare_parameter<double>("pass_z_max", pass_z_max_);
 
     latency_adapt_point_threshold_ = declare_parameter<int>("latency_adapt_point_threshold", latency_adapt_point_threshold_);
     latency_adapt_target_points_ = declare_parameter<int>("latency_adapt_target_points", latency_adapt_target_points_);

     near_range_ = declare_parameter<double>("near_range", near_range_);
     near_voxel_size_ = declare_parameter<double>("near_voxel_size", near_voxel_size_);
     far_voxel_size_ = declare_parameter<double>("far_voxel_size", far_voxel_size_);
 
     near_dbscan_epsilon_ = declare_parameter<double>("near_dbscan_epsilon", near_dbscan_epsilon_);
     near_dbscan_min_points_ = declare_parameter<int>("near_dbscan_min_points", near_dbscan_min_points_);
     far_dbscan_epsilon_ = declare_parameter<double>("far_dbscan_epsilon", far_dbscan_epsilon_);
     far_dbscan_min_points_ = declare_parameter<int>("far_dbscan_min_points", far_dbscan_min_points_);
 
     reflectivity_diff_ = declare_parameter<double>("reflectivity_diff", reflectivity_diff_);
     cluster_max_size_ = declare_parameter<int>("cluster_max_size", cluster_max_size_);
     max_ground_clearance_ = declare_parameter<double>("max_ground_clearance", max_ground_clearance_);
     use_pass_through_ = declare_parameter<bool>("use_pass_through_filter", use_pass_through_);
 
     max_detection_distance_person_ = declare_parameter<double>("max_detection_distance_person", max_detection_distance_person_);
     strict_distance_threshold_person_ = declare_parameter<double>("strict_distance_threshold_person", strict_distance_threshold_person_);
     verbose_person_classifier_ = declare_parameter<bool>("verbose_person_classifier", verbose_person_classifier_);
 
     enable_car_ = declare_parameter<bool>("enable_car", enable_car_);
     enable_pedestrian_ = declare_parameter<bool>("enable_pedestrian", enable_pedestrian_);
     enable_truck_ = declare_parameter<bool>("enable_truck", enable_truck_);
     enable_bicycle_ = declare_parameter<bool>("enable_bicycle", enable_bicycle_);
     enable_motorcycle_ = declare_parameter<bool>("enable_motorcycle", enable_motorcycle_);
     enable_semi_truck_ = declare_parameter<bool>("enable_semi_truck", enable_semi_truck_);
     enable_bus_ = declare_parameter<bool>("enable_bus", enable_bus_);
     enable_train_ = declare_parameter<bool>("enable_train", enable_train_);
     enable_parallel_processing_ = declare_parameter<bool>("enable_parallel_processing", enable_parallel_processing_);
 
     tracking_association_threshold_ = declare_parameter<double>("tracking_association_threshold", tracking_association_threshold_);
     max_missed_frames_ = declare_parameter<int>("max_missed_frames", max_missed_frames_);
 
     rebuildDetectionClassList();
   }
 
   void setupParameterCallback()
   {
     param_cb_handle_ = this->add_on_set_parameters_callback(
       [this](const std::vector<rclcpp::Parameter> &params)
       {
         for (const auto &p : params) {
           const auto &n = p.get_name();
           if (n == "pass_x_min") pass_x_min_ = p.as_double();
           else if (n == "pass_x_max") pass_x_max_ = p.as_double();
           else if (n == "pass_y_min") pass_y_min_ = p.as_double();
           else if (n == "pass_y_max") pass_y_max_ = p.as_double();
           else if (n == "pass_z_min") pass_z_min_ = p.as_double();
           else if (n == "pass_z_max") pass_z_max_ = p.as_double();
           else if (n == "latency_adapt_point_threshold") latency_adapt_point_threshold_ = p.as_int();
           else if (n == "latency_adapt_target_points") latency_adapt_target_points_ = p.as_int();
           else if (n == "near_range") near_range_ = p.as_double();
           else if (n == "near_voxel_size") near_voxel_size_ = p.as_double();
           else if (n == "far_voxel_size") far_voxel_size_ = p.as_double();
           else if (n == "near_dbscan_epsilon") near_dbscan_epsilon_ = p.as_double();
           else if (n == "near_dbscan_min_points") near_dbscan_min_points_ = p.as_int();
           else if (n == "far_dbscan_epsilon") far_dbscan_epsilon_ = p.as_double();
           else if (n == "far_dbscan_min_points") far_dbscan_min_points_ = p.as_int();
           else if (n == "reflectivity_diff") reflectivity_diff_ = p.as_double();
           else if (n == "cluster_max_size") cluster_max_size_ = p.as_int();
           else if (n == "max_ground_clearance") max_ground_clearance_ = p.as_double();
           else if (n == "pre_split_voxel_size") pre_split_voxel_size_ = p.as_double();
           else if (n == "clustering_algorithm") clustering_algorithm_ = p.as_string();
           else if (n == "adaptive_threshold") adaptive_threshold_ = p.as_double();
           else if (n == "adaptive_epsilon_multiplier") adaptive_epsilon_multiplier_ = p.as_double();
           else if (n == "adaptive_min_points_multiplier") adaptive_min_points_multiplier_ = p.as_double();
           else if (n == "near_dbscan_epsilon_tuned") near_dbscan_epsilon_tuned_ = p.as_double();
           else if (n == "far_dbscan_epsilon_tuned") far_dbscan_epsilon_tuned_ = p.as_double();
           else if (n == "far_dbscan_min_points_tuned") far_dbscan_min_points_tuned_ = p.as_int();
           else if (n == "drop_oldest_on_full") drop_oldest_on_full_ = p.as_bool();
           else if (n == "metrics_period") metrics_period_ = p.as_double();
           else if (n == "enable_blob_detection") enable_blob_detection_ = p.as_bool();
           else if (n == "blob_color_r") blob_color_r_ = p.as_double();
           else if (n == "blob_color_g") blob_color_g_ = p.as_double();
           else if (n == "blob_color_b") blob_color_b_ = p.as_double();
           else if (n == "blob_color_a") blob_color_a_ = p.as_double();
           else if (n == "max_detection_distance_person") max_detection_distance_person_ = p.as_double();
           else if (n == "strict_distance_threshold_person") strict_distance_threshold_person_ = p.as_double();
           else if (n == "verbose_person_classifier") verbose_person_classifier_ = p.as_bool();
           else if (n == "enable_car") enable_car_ = p.as_bool();
           else if (n == "enable_pedestrian") enable_pedestrian_ = p.as_bool();
           else if (n == "enable_truck") enable_truck_ = p.as_bool();
           else if (n == "enable_bicycle") enable_bicycle_ = p.as_bool();
           else if (n == "enable_motorcycle") enable_motorcycle_ = p.as_bool();
           else if (n == "enable_semi_truck") enable_semi_truck_ = p.as_bool();
           else if (n == "enable_bus") enable_bus_ = p.as_bool();
           else if (n == "enable_train") enable_train_ = p.as_bool();
           else if (n == "enable_parallel_processing") enable_parallel_processing_ = p.as_bool();
           else if (n == "tracking_association_threshold") tracking_association_threshold_ = p.as_double();
           else if (n == "max_missed_frames") max_missed_frames_ = p.as_int();
         }
 
         rebuildDetectionClassList();
         RCLCPP_INFO(this->get_logger(), "Parameters updated.");
         auto result = rcl_interfaces::msg::SetParametersResult();
         result.successful = true;
         return result;
       }
     );
 
     metrics_timer_ = this->create_wall_timer(
       std::chrono::duration<double>(std::max(0.1, metrics_period_)),
       [this]() {
         RCLCPP_INFO_THROTTLE(
           this->get_logger(), *this->get_clock(), 2000,
           "Queue=%zu (hw=%zu) frames=%llu tracks=%zu",
           queue_.size(),
           static_cast<size_t>(q_high_watermark_.load()),
           static_cast<unsigned long long>(frames_processed_.load()),
           tracks_.size()
         );
       }
     );
   }
 
   void rebuildDetectionClassList()
   {
     detection_classes_.clear();
     if (enable_car_) detection_classes_.emplace_back("car");
     if (enable_pedestrian_) detection_classes_.emplace_back("pedestrian");
     if (enable_truck_) detection_classes_.emplace_back("truck");
     if (enable_bicycle_) detection_classes_.emplace_back("bicycle");
     if (enable_motorcycle_) detection_classes_.emplace_back("motorcycle");
     if (enable_semi_truck_) detection_classes_.emplace_back("semi_truck");
     if (enable_bus_) detection_classes_.emplace_back("bus");
     if (enable_train_) detection_classes_.emplace_back("train");
     if (enable_blob_detection_) detection_classes_.emplace_back("unknown");
   }
 
   // ==========================================================================
   // Publishers/Subscribers
   // ==========================================================================
 
   void initializePublishers()
   {
     auto qos = rclcpp::QoS(rclcpp::KeepLast(1));
     detections_pub_ = this->create_publisher<metroml_msgs::msg::DetectedObjectArrayStamped>(output_topic_, qos);
     debug_markers_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/cluster_markers", qos);
     point_cloud_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(out_cloud_topic_, qos);
     segmented_cloud_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cluster_points", qos);
   }
 
   void initializeSubscriber()
   {
     auto qos = rclcpp::SensorDataQoS().keep_last(1);
     cloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
       input_topic_, qos,
       std::bind(&AdaptiveDBSCANNode::cloudCallback, this, std::placeholders::_1)
     );
   }
 
   // ==========================================================================
   // Worker thread management
   // ==========================================================================
 
   void startWorkers()
   {
     const unsigned hc = std::max(2u, std::thread::hardware_concurrency());
     const unsigned n_workers = (num_worker_threads_ > 0) ? static_cast<unsigned>(num_worker_threads_)
                                                          : std::max(1u, hc - 1);
     workers_.reserve(n_workers);
     for (unsigned i = 0; i < n_workers; ++i) {
       workers_.emplace_back([this, i]{ workerLoop(i); });
     }
     RCLCPP_INFO(this->get_logger(), "Started %u worker threads", static_cast<unsigned>(workers_.size()));
   }
 
   void stopWorkers()
   {
     stop_.store(true, std::memory_order_relaxed);
     q_cv_.notify_all();
     for (auto &t : workers_) {
       if (t.joinable()) t.join();
     }
     workers_.clear();
   }
 
   // ==========================================================================
   // ID ASSIGNMENT - Only assigns IDs, markers use RAW detection positions
   // ==========================================================================
 
   /**
    * @brief Assign track IDs to detections for consistent marker IDs
    *        IMPORTANT: This does NOT modify detection positions - markers use raw positions
    */
   void assignTrackIDs(std::vector<Detection>& detections)
   {
     std::lock_guard<std::mutex> lock(tracker_mtx_);
 
     // Increment missed frames for all tracks
     for (auto& [id, track] : tracks_) {
       track.missed_frames++;
     }
 
     // Track which detections have been matched
     std::vector<bool> detection_matched(detections.size(), false);
     std::unordered_set<int> matched_track_ids;
 
     // Greedy nearest-neighbor association for ID assignment only
     for (size_t d = 0; d < detections.size(); ++d) {
       auto& det = detections[d];
 
       int best_track_id = -1;
       double best_dist = tracking_association_threshold_;
 
       for (auto& [track_id, track] : tracks_) {
         if (matched_track_ids.count(track_id)) continue;
 
         // Compute 2D distance using track's last known position
         double dx = det.bbox.center_x - track.last_x;
         double dy = det.bbox.center_y - track.last_y;
         double dist = std::sqrt(dx * dx + dy * dy);
 
         // Small penalty for class mismatch
         if (det.label != track.label) {
           dist += 0.3;
         }
 
         if (dist < best_dist) {
           best_dist = dist;
           best_track_id = track_id;
         }
       }
 
       if (best_track_id >= 0) {
         // Assign existing track ID to this detection
         det.track_id = best_track_id;
         
         // Update track's last known position (for next frame's association only)
         auto& track = tracks_[best_track_id];
         track.last_x = det.bbox.center_x;
         track.last_y = det.bbox.center_y;
         track.label = det.label;
         track.missed_frames = 0;
 
         matched_track_ids.insert(best_track_id);
         detection_matched[d] = true;
       }
     }
 
     // Create new tracks for unmatched detections
     for (size_t d = 0; d < detections.size(); ++d) {
       if (detection_matched[d]) continue;
 
       auto& det = detections[d];
 
       // Create new track
       TrackInfo new_track;
       new_track.id = next_track_id_++;
       new_track.label = det.label;
       new_track.last_x = det.bbox.center_x;
       new_track.last_y = det.bbox.center_y;
       new_track.missed_frames = 0;
 
       tracks_[new_track.id] = new_track;
       det.track_id = new_track.id;
     }
 
     // Remove stale tracks
     std::vector<int> to_remove;
     for (auto& [id, track] : tracks_) {
       if (track.missed_frames > max_missed_frames_) {
         to_remove.push_back(id);
       }
     }
     for (int id : to_remove) {
       tracks_.erase(id);
     }
   }
 
   /**
    * @brief Create markers directly from detections using their RAW positions
    *        No smoothing, no prediction - markers are exactly where detections are.
    *        Uses current time for header.stamp so visualization shows them immediately (reduces perceived delay for fast-moving objects).
    */
   void createMarkersFromDetections(
     const std::vector<Detection>& detections,
     const std_msgs::msg::Header& header,
     visualization_msgs::msg::MarkerArray& markers)
   {
     std::lock_guard<std::mutex> lock(tracker_mtx_);

     std::unordered_set<int> current_ids;

     // Use current time for stamp so markers display immediately; keep frame_id for correct TF
     std_msgs::msg::Header marker_header;
     marker_header.frame_id = header.frame_id;
     marker_header.stamp = this->now();

     for (const auto& det : detections) {
       if (det.track_id < 0) continue;

       current_ids.insert(det.track_id);

       const auto& bb = det.bbox;
       const std::string& cls_lower = det.label;

       // Create bounding box marker at EXACT detection position
       visualization_msgs::msg::Marker box;
       box.header = marker_header;
       box.ns = "detections";
       box.id = det.track_id;
       box.type = visualization_msgs::msg::Marker::LINE_LIST;
       box.action = visualization_msgs::msg::Marker::ADD;
 
       // USE RAW DETECTION POSITION - no smoothing!
       box.pose.position.x = bb.center_x;
       box.pose.position.y = bb.center_y;
       box.pose.position.z = bb.center_z;
 
       Eigen::Quaternionf q(Eigen::AngleAxisf(bb.yaw, Eigen::Vector3f::UnitZ()));
       box.pose.orientation.x = q.x();
       box.pose.orientation.y = q.y();
       box.pose.orientation.z = q.z();
       box.pose.orientation.w = q.w();
 
       box.scale.x = 0.05;  // Line width
 
       // Color by class
       box.color.a = std::max(det.confidence, 0.5f);
       if (cls_lower == "pedestrian") {
         box.color.r = 1.0f; box.color.g = 0.0f; box.color.b = 0.0f;
       } else if (cls_lower == "car") {
         box.color.r = 0.0f; box.color.g = 0.0f; box.color.b = 1.0f;
       } else if (cls_lower == "truck") {
         box.color.r = 0.2f; box.color.g = 0.2f; box.color.b = 0.2f;
       } else if (cls_lower == "bicycle") {
         box.color.r = 0.0f; box.color.g = 1.0f; box.color.b = 0.0f;
       } else if (cls_lower == "motorcycle") {
         box.color.r = 0.0f; box.color.g = 1.0f; box.color.b = 1.0f;
       } else if (cls_lower == "semi_truck") {
         box.color.r = 0.5f; box.color.g = 0.0f; box.color.b = 0.5f;
       } else if (cls_lower == "bus") {
         box.color.r = 1.0f; box.color.g = 0.5f; box.color.b = 0.0f;
       } else if (cls_lower == "train") {
         box.color.r = 0.5f; box.color.g = 0.5f; box.color.b = 0.5f;
       } else {
         // Unknown - use blob colors or cube
         box.type = visualization_msgs::msg::Marker::CUBE;
         box.scale.x = bb.length;
         box.scale.y = bb.width;
         box.scale.z = bb.height;
         box.color.r = static_cast<float>(std::clamp(blob_color_r_, 0.0, 1.0));
         box.color.g = static_cast<float>(std::clamp(blob_color_g_, 0.0, 1.0));
         box.color.b = static_cast<float>(std::clamp(blob_color_b_, 0.0, 1.0));
         box.color.a = static_cast<float>(std::clamp(blob_color_a_, 0.0, 1.0));
       }
 
       // Persistent marker
       box.lifetime = rclcpp::Duration::from_seconds(0.0);
 
       if (box.type == visualization_msgs::msg::Marker::LINE_LIST) {
         // Define 8 corners for wireframe box
         const double hx = 0.5 * bb.length;
         const double hy = 0.5 * bb.width;
         const double hz = 0.5 * bb.height;
 
         geometry_msgs::msg::Point p[8];
         p[0].x = -hx; p[0].y = -hy; p[0].z = -hz;
         p[1].x =  hx; p[1].y = -hy; p[1].z = -hz;
         p[2].x =  hx; p[2].y =  hy; p[2].z = -hz;
         p[3].x = -hx; p[3].y =  hy; p[3].z = -hz;
         p[4].x = -hx; p[4].y = -hy; p[4].z =  hz;
         p[5].x =  hx; p[5].y = -hy; p[5].z =  hz;
         p[6].x =  hx; p[6].y =  hy; p[6].z =  hz;
         p[7].x = -hx; p[7].y =  hy; p[7].z =  hz;
 
         // 12 edges
         box.points.push_back(p[0]); box.points.push_back(p[1]);
         box.points.push_back(p[1]); box.points.push_back(p[2]);
         box.points.push_back(p[2]); box.points.push_back(p[3]);
         box.points.push_back(p[3]); box.points.push_back(p[0]);
         box.points.push_back(p[4]); box.points.push_back(p[5]);
         box.points.push_back(p[5]); box.points.push_back(p[6]);
         box.points.push_back(p[6]); box.points.push_back(p[7]);
         box.points.push_back(p[7]); box.points.push_back(p[4]);
         box.points.push_back(p[0]); box.points.push_back(p[4]);
         box.points.push_back(p[1]); box.points.push_back(p[5]);
         box.points.push_back(p[2]); box.points.push_back(p[6]);
         box.points.push_back(p[3]); box.points.push_back(p[7]);
       }
 
       markers.markers.push_back(box);
 
       // Text marker at EXACT detection position
       if (publish_text_markers_) {
         visualization_msgs::msg::Marker text;
         text.header = marker_header;
         text.ns = "labels";
         text.id = det.track_id;
         text.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
         text.action = visualization_msgs::msg::Marker::ADD;
         text.pose.position.x = bb.center_x;
         text.pose.position.y = bb.center_y;
         text.pose.position.z = bb.center_z + bb.height * 0.5f + 0.3f;
         text.pose.orientation.w = 1.0;
         text.scale.z = 0.4;
         text.color.r = text.color.g = text.color.b = 1.0f;
         text.color.a = 1.0f;
         text.lifetime = rclcpp::Duration::from_seconds(0.0);
 
         std::ostringstream label;
         label.setf(std::ios::fixed);
         label.precision(2);
         label << cls_lower << " L:" << bb.length << " W:" << bb.width << " H:" << bb.height;
         text.text = label.str();
 
         markers.markers.push_back(text);
       }
     }
 
     // Delete markers for tracks that no longer exist
     for (int old_id : previous_marker_ids_) {
       if (current_ids.find(old_id) == current_ids.end()) {
         visualization_msgs::msg::Marker del;
         del.header = marker_header;
         del.ns = "detections";
         del.id = old_id;
         del.action = visualization_msgs::msg::Marker::DELETE;
         markers.markers.push_back(del);
 
         if (publish_text_markers_) {
           visualization_msgs::msg::Marker del_text;
           del_text.header = marker_header;
           del_text.ns = "labels";
           del_text.id = old_id;
           del_text.action = visualization_msgs::msg::Marker::DELETE;
           markers.markers.push_back(del_text);
         }
       }
     }
 
     previous_marker_ids_ = current_ids;
   }
 
   // ==========================================================================
   // Callbacks and main processing
   // ==========================================================================
 
   void cloudCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg)
   {
     if (enable_async_) {
       {
         std::unique_lock<std::mutex> lk(q_mtx_);
         if (queue_.size() >= max_processing_queue_size_) {
           if (drop_oldest_on_full_) {
             if (!queue_.empty()) queue_.pop_front();
             RCLCPP_WARN_THROTTLE(
               this->get_logger(), *this->get_clock(), 2000,
               "Processing queue full (%zu). Dropping oldest frame.", queue_.size()
             );
           } else {
             q_cv_.wait(lk, [&]{ return stop_.load() || queue_.size() < max_processing_queue_size_; });
           }
         }
         if (!stop_.load()) queue_.push_back(msg);
         const size_t qsz = queue_.size();
         size_t hw = q_high_watermark_.load(std::memory_order_relaxed);
         if (qsz > hw) q_high_watermark_.store(qsz, std::memory_order_relaxed);
       }
       q_cv_.notify_one();
       return;
     }
 
     // Synchronous path
     processFrame(msg);
   }
 
   void workerLoop(size_t worker_id)
   {
     while (!stop_.load(std::memory_order_relaxed)) {
       sensor_msgs::msg::PointCloud2::ConstSharedPtr msg;
       {
         std::unique_lock<std::mutex> lk(q_mtx_);
         q_cv_.wait(lk, [&]{ return stop_.load() || !queue_.empty(); });
         if (stop_.load() && queue_.empty()) break;
         msg = std::move(queue_.front());
         queue_.pop_front();
       }
 
       try {
         processFrame(msg);
         frames_processed_.fetch_add(1, std::memory_order_relaxed);
       } catch (const std::exception &e) {
         RCLCPP_ERROR(this->get_logger(), "Worker %zu exception: %s", worker_id, e.what());
       } catch (...) {
         RCLCPP_ERROR(this->get_logger(), "Worker %zu unknown exception", worker_id);
       }
     }
   }
 
   /**
    * @brief Main frame processing function
    */
   void processFrame(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg)
   {
     auto start_time = std::chrono::steady_clock::now();
 
     auto cloud_in = std::make_shared<PointCloudT>();
     pcl::fromROSMsg(*msg, *cloud_in);
     if (cloud_in->empty()) return;
 
     // Filter and downsample
     auto filtered = filterCloud(cloud_in);
     if (pre_split_voxel_size_ > 0.001) {
       pcl::VoxelGrid<PointT> vg;
       vg.setLeafSize(pre_split_voxel_size_, pre_split_voxel_size_, pre_split_voxel_size_);
       auto tmp = std::make_shared<PointCloudT>();
       vg.setInputCloud(filtered);
       vg.filter(*tmp);
       filtered.swap(tmp);
     }

     // Latency adaptation: when point count is high, downsample more so processing time stays bounded (reduces marker lag)
     if (latency_adapt_point_threshold_ > 0 && latency_adapt_target_points_ > 0 &&
         static_cast<int>(filtered->size()) > latency_adapt_point_threshold_) {
       double base = (pre_split_voxel_size_ > 0.001) ? pre_split_voxel_size_ : 0.08;
       double scale = std::pow(static_cast<double>(filtered->size()) / static_cast<double>(latency_adapt_target_points_), 1.0 / 3.0);
       double leaf = base * std::min(scale, 3.0);  // cap scale so we don't over-downsample
       pcl::VoxelGrid<PointT> vg;
       vg.setLeafSize(leaf, leaf, leaf);
       auto tmp = std::make_shared<PointCloudT>();
       vg.setInputCloud(filtered);
       vg.filter(*tmp);
       filtered.swap(tmp);
     }

     // Split into near/far
     auto near_cloud = std::make_shared<PointCloudT>();
     auto far_cloud = std::make_shared<PointCloudT>();
     splitCloud(filtered, near_cloud, far_cloud);
 
     // Compute effective parameters
     const double near_eps = (near_dbscan_epsilon_tuned_ > 1e-6) ? near_dbscan_epsilon_tuned_ : near_dbscan_epsilon_;
     const double far_eps = (far_dbscan_epsilon_tuned_ > 1e-6) ? far_dbscan_epsilon_tuned_ : far_dbscan_epsilon_;
     const int far_minp = (far_dbscan_min_points_tuned_ > 0) ? far_dbscan_min_points_tuned_ : far_dbscan_min_points_;
     const double near_voxel_eff = (pre_split_voxel_size_ > 0.001) ? 0.0 : near_voxel_size_;
     const double far_voxel_eff = (pre_split_voxel_size_ > 0.001) ? 0.0 : far_voxel_size_;
 
     // Build segmented cloud
     auto segmented = std::make_shared<PointCloudT>();
     int cluster_id_counter = 0;
 
     // Collect detections
     std::vector<Detection> all_detections;
     metroml_msgs::msg::DetectedObjectArrayStamped detections;
     detections.header = msg->header;
 
     // Process near clusters
     std::vector<Detection> near_dets;
     metroml_msgs::msg::DetectedObjectArrayStamped near_det_msgs;
     near_det_msgs.header = msg->header;
     processClustersForTracking(near_cloud, near_eps, near_dbscan_min_points_, near_voxel_eff,
                                near_dets, near_det_msgs, segmented, &cluster_id_counter);
 
     // Process far clusters
     std::vector<Detection> far_dets;
     metroml_msgs::msg::DetectedObjectArrayStamped far_det_msgs;
     far_det_msgs.header = msg->header;
     processClustersForTracking(far_cloud, far_eps, far_minp, far_voxel_eff,
                                far_dets, far_det_msgs, segmented, &cluster_id_counter);
 
     // Combine detections
     all_detections.insert(all_detections.end(), near_dets.begin(), near_dets.end());
     all_detections.insert(all_detections.end(), far_dets.begin(), far_dets.end());
     detections.objects.insert(detections.objects.end(), near_det_msgs.objects.begin(), near_det_msgs.objects.end());
     detections.objects.insert(detections.objects.end(), far_det_msgs.objects.begin(), far_det_msgs.objects.end());
 
     // Assign track IDs (for marker consistency only - doesn't change positions)
     assignTrackIDs(all_detections);
 
     // Create markers directly from raw detection positions
     visualization_msgs::msg::MarkerArray markers;
     createMarkersFromDetections(all_detections, msg->header, markers);

     // Publish markers first so visualization sees them with minimal latency (helps fast-moving objects)
     if (!markers.markers.empty()) {
       debug_markers_pub_->publish(markers);
     }

     detections_pub_->publish(detections);
     point_cloud_pub_->publish(*msg);
 
     // Publish segmented cloud
     if (segmented_cloud_pub_ && !segmented->empty()) {
       sensor_msgs::msg::PointCloud2 seg_msg;
       pcl::toROSMsg(*segmented, seg_msg);
       seg_msg.header = msg->header;
       segmented_cloud_pub_->publish(seg_msg);
     }
 
     if (benchmark_mode_) {
       auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
         std::chrono::steady_clock::now() - start_time);
       RCLCPP_INFO(this->get_logger(), "Processing: %ld ms | dets=%zu tracks=%zu",
                   dt.count(), detections.objects.size(), tracks_.size());
     }
   }
 
   // ==========================================================================
   // Cluster processing
   // ==========================================================================
 
   void processClustersForTracking(
     const std::shared_ptr<PointCloudT>& cloud,
     double db_eps,
     int db_min_pts,
     double voxel,
     std::vector<Detection>& detections_out,
     metroml_msgs::msg::DetectedObjectArrayStamped& dets,
     const std::shared_ptr<PointCloudT>& segmented_cloud,
     int* cluster_id_counter)
   {
     if (!cloud || cloud->empty()) return;
 
     // Voxel grid downsampling
     auto down = std::make_shared<PointCloudT>();
     if (voxel > 1e-6) {
       pcl::VoxelGrid<PointT> vg;
       vg.setLeafSize(voxel, voxel, voxel);
       vg.setInputCloud(cloud);
       vg.filter(*down);
     } else {
       *down = *cloud;
     }
     if (down->empty()) return;
 
     // Clustering
     std::vector<pcl::PointIndices> clusters;
     double eff_eps = db_eps;
     int eff_min_pts = db_min_pts;
 
     if (clustering_algorithm_ == "adaptive") {
       if (down->size() < adaptive_threshold_) {
         eff_eps *= adaptive_epsilon_multiplier_;
         eff_min_pts = std::max(1, static_cast<int>(eff_min_pts * adaptive_min_points_multiplier_));
       }
       clusters = dbscanCluster(down, eff_eps, eff_min_pts, reflectivity_diff_, cluster_max_size_);
     } else if (clustering_algorithm_ == "euclidean") {
       clusters = euclideanCluster(down, db_eps, db_min_pts, cluster_max_size_);
     } else {
       clusters = dbscanCluster(down, db_eps, db_min_pts, reflectivity_diff_, cluster_max_size_);
     }
 
     // Process each cluster
     for (const auto& ci : clusters) {
       int this_cluster_id = 0;
       if (segmented_cloud && cluster_id_counter) {
         (*cluster_id_counter)++;
         this_cluster_id = *cluster_id_counter;
       }
 
       auto cl = std::make_shared<PointCloudT>();
       cl->reserve(ci.indices.size());
       for (int i : ci.indices) {
         const auto& src_pt = down->points[i];
         cl->push_back(src_pt);
         if (segmented_cloud && this_cluster_id > 0) {
           PointT seg_pt = src_pt;
           seg_pt.intensity = static_cast<float>(this_cluster_id);
           segmented_cloud->push_back(seg_pt);
         }
       }
       if (cl->empty()) continue;
 
       OrientedBBox2D bb = computeOrientedBBox(cl);
       ClassificationResult cls = classifyCluster(cl, bb);
 
       // Filter by class
       std::string cls_lower = cls.label;
       std::transform(cls_lower.begin(), cls_lower.end(), cls_lower.begin(), ::tolower);
       const bool is_unknown = (cls_lower == "unknown");
       if (is_unknown && !enable_blob_detection_) continue;
       bool wanted = detection_classes_.empty() ||
                     (std::find(detection_classes_.begin(), detection_classes_.end(), cls_lower) != detection_classes_.end());
       if (!wanted) continue;
 
       // Add to detections (track_id will be assigned later)
       Detection det;
       det.track_id = -1;
       det.bbox = bb;
       det.label = cls_lower;
       det.confidence = cls.confidence;
       detections_out.push_back(det);
 
       // Create DetectedObject message
       metroml_msgs::msg::DetectedObject det_msg;
       det_msg.pose.position.x = bb.center_x;
       det_msg.pose.position.y = bb.center_y;
       det_msg.pose.position.z = bb.center_z;
 
       Eigen::Quaternionf q(Eigen::AngleAxisf(bb.yaw, Eigen::Vector3f::UnitZ()));
       det_msg.pose.orientation.x = q.x();
       det_msg.pose.orientation.y = q.y();
       det_msg.pose.orientation.z = q.z();
       det_msg.pose.orientation.w = q.w();
 
       det_msg.scale.x = bb.length;
       det_msg.scale.y = bb.width;
       det_msg.scale.z = bb.height;
       det_msg.confidence_score = cls.confidence;
       det_msg.score = 1.0f;
       det_msg.length = std::max({bb.length, bb.width, bb.height});
 
       det_msg.source = metroml_msgs::msg::DetectedObject::SOURCE_RULES;
       det_msg.dl_trigger_reason = metroml_msgs::msg::DetectedObject::TRIGGER_NONE;
       det_msg.model_version = "";
 
       if (cls_lower == "car") {
         det_msg.label = metroml_msgs::msg::DetectedObject::CAR;
         det_msg.meta_label = metroml_msgs::msg::DetectedObject::LARGE_CAR;
       } else if (cls_lower == "truck") {
         det_msg.label = metroml_msgs::msg::DetectedObject::CAR;
         det_msg.meta_label = metroml_msgs::msg::DetectedObject::TRUCK;
       } else if (cls_lower == "semi_truck") {
         det_msg.label = metroml_msgs::msg::DetectedObject::CAR;
         det_msg.meta_label = metroml_msgs::msg::DetectedObject::SEMI_TRUCK;
       } else if (cls_lower == "bus") {
         det_msg.label = metroml_msgs::msg::DetectedObject::CAR;
         det_msg.meta_label = metroml_msgs::msg::DetectedObject::BUS;
       } else if (cls_lower == "train") {
         det_msg.label = metroml_msgs::msg::DetectedObject::CAR;
         det_msg.meta_label = metroml_msgs::msg::DetectedObject::TRAIN;
       } else if (cls_lower == "pedestrian") {
         det_msg.label = metroml_msgs::msg::DetectedObject::PEDESTRIAN;
         det_msg.meta_label = metroml_msgs::msg::DetectedObject::LARGE_PEDESTRIAN;
       } else if (cls_lower == "bicycle") {
         det_msg.label = metroml_msgs::msg::DetectedObject::CYCLIST;
         det_msg.meta_label = metroml_msgs::msg::DetectedObject::BICYCLE;
       } else if (cls_lower == "motorcycle") {
         det_msg.label = metroml_msgs::msg::DetectedObject::CYCLIST;
         det_msg.meta_label = metroml_msgs::msg::DetectedObject::MOTORCYCLE;
       } else if (is_unknown) {
         det_msg.label = 255;
         det_msg.meta_label = 0;
       }
       dets.objects.push_back(det_msg);
     }
   }
 
   // ==========================================================================
   // Point cloud processing utilities
   // ==========================================================================
 
   std::shared_ptr<PointCloudT> filterCloud(const std::shared_ptr<PointCloudT>& cloud)
   {
     auto out = std::make_shared<PointCloudT>(*cloud);
     if (!use_pass_through_) return out;
 
     pcl::PassThrough<PointT> pass;
     pass.setInputCloud(out);
     pass.setFilterFieldName("x");
     pass.setFilterLimits(pass_x_min_, pass_x_max_);
     pass.filter(*out);
 
     pass.setInputCloud(out);
     pass.setFilterFieldName("y");
     pass.setFilterLimits(pass_y_min_, pass_y_max_);
     pass.filter(*out);
 
     pass.setInputCloud(out);
     pass.setFilterFieldName("z");
     pass.setFilterLimits(pass_z_min_, pass_z_max_);
     pass.filter(*out);
 
     return out;
   }
 
   void splitCloud(const std::shared_ptr<PointCloudT>& in,
                   std::shared_ptr<PointCloudT>& near_out,
                   std::shared_ptr<PointCloudT>& far_out)
   {
     near_out->clear();
     far_out->clear();
     near_out->reserve(in->size());
     far_out->reserve(in->size());
 
     for (const auto& pt : *in) {
       float dist = std::sqrt(pt.x * pt.x + pt.y * pt.y);
       (dist <= near_range_ ? *near_out : *far_out).push_back(pt);
     }
   }
 
   bool withinFeatureThreshold(const PointT& p1, const PointT& p2, double refl_thresh)
   {
     return std::fabs(p1.intensity - p2.intensity) <= refl_thresh;
   }
 
   // ==========================================================================
   // Clustering algorithms
   // ==========================================================================
 
   std::vector<pcl::PointIndices> dbscanCluster(
     const std::shared_ptr<PointCloudT>& cloud,
     double epsilon,
     int min_points,
     double reflectivity_diff_threshold,
     int max_cluster_size)
   {
     std::vector<pcl::PointIndices> clusters;
     if (cloud->empty()) return clusters;
 
     pcl::search::KdTree<PointT>::Ptr kdtree(new pcl::search::KdTree<PointT>);
     kdtree->setInputCloud(cloud);
 
     const int n = static_cast<int>(cloud->size());
     std::vector<bool> visited(n, false);
     std::vector<int> cid(n, -1);
     int current_cluster = 0;
 
     thread_local std::vector<int> tls_nn;
     thread_local std::vector<float> tls_d2;
 
     auto regionQuery = [&](int idx) {
       tls_nn.clear();
       tls_d2.clear();
       kdtree->radiusSearch(cloud->points[idx], epsilon, tls_nn, tls_d2);
       std::vector<int> out;
       out.reserve(tls_nn.size());
       for (int j : tls_nn) {
         if (withinFeatureThreshold(cloud->points[idx], cloud->points[j], reflectivity_diff_threshold)) {
           out.push_back(j);
         }
       }
       return out;
     };
 
     for (int i = 0; i < n; ++i) {
       if (visited[i]) continue;
       visited[i] = true;
 
       auto neigh = regionQuery(i);
       if (static_cast<int>(neigh.size()) < min_points) {
         cid[i] = -1;
         continue;
       }
 
       cid[i] = current_cluster;
       std::queue<int> Q;
       for (int j : neigh) Q.push(j);
 
       while (!Q.empty()) {
         int k = Q.front();
         Q.pop();
         if (!visited[k]) {
           visited[k] = true;
           auto neigh2 = regionQuery(k);
           if (static_cast<int>(neigh2.size()) >= min_points) {
             for (int j : neigh2) {
               if (!visited[j]) Q.push(j);
             }
           }
         }
         if (cid[k] < 0) cid[k] = current_cluster;
       }
       ++current_cluster;
     }
 
     clusters.resize(current_cluster);
     for (int i = 0; i < n; ++i) {
       if (cid[i] >= 0) clusters[cid[i]].indices.push_back(i);
     }
 
     std::vector<pcl::PointIndices> filtered;
     filtered.reserve(clusters.size());
     for (auto& c : clusters) {
       if (static_cast<int>(c.indices.size()) <= max_cluster_size) {
         filtered.push_back(c);
       }
     }
 
     return filtered;
   }
 
   std::vector<pcl::PointIndices> euclideanCluster(
     const std::shared_ptr<PointCloudT>& cloud,
     double epsilon,
     int min_points,
     int max_cluster_size)
   {
     std::vector<pcl::PointIndices> clusters;
     if (cloud->empty()) return clusters;
 
     pcl::search::KdTree<PointT>::Ptr tree(new pcl::search::KdTree<PointT>);
     tree->setInputCloud(cloud);
 
     pcl::EuclideanClusterExtraction<PointT> ec;
     ec.setClusterTolerance(epsilon);
     ec.setMinClusterSize(min_points);
     ec.setMaxClusterSize(max_cluster_size);
     ec.setSearchMethod(tree);
     ec.setInputCloud(cloud);
     ec.extract(clusters);
 
     return clusters;
   }
 
   // ==========================================================================
   // Bounding box computation
   // ==========================================================================
 
   OrientedBBox2D computeOrientedBBox(const std::shared_ptr<PointCloudT>& cluster)
   {
     OrientedBBox2D bb{};
     if (cluster->empty()) return bb;
 
     Eigen::Vector4f centroid;
     pcl::compute3DCentroid(*cluster, centroid);
 
     Eigen::Matrix2f C = Eigen::Matrix2f::Zero();
     for (const auto& p : *cluster) {
       float dx = p.x - centroid[0];
       float dy = p.y - centroid[1];
       C(0, 0) += dx * dx;
       C(0, 1) += dx * dy;
       C(1, 0) += dx * dy;
       C(1, 1) += dy * dy;
     }
     C /= static_cast<float>(cluster->size());
 
     Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f> es(C);
     Eigen::Vector2f major = es.eigenvectors().col(1).normalized();
     float yaw = std::atan2(major[1], major[0]);
 
     float cos_y = std::cos(-yaw), sin_y = std::sin(-yaw);
     float min_x = 1e9f, max_x = -1e9f, min_y = 1e9f, max_y = -1e9f, min_z = 1e9f, max_z = -1e9f;
 
     for (const auto& p : *cluster) {
       float rx = (p.x - centroid[0]) * cos_y - (p.y - centroid[1]) * sin_y;
       float ry = (p.x - centroid[0]) * sin_y + (p.y - centroid[1]) * cos_y;
 
       min_x = std::min(min_x, rx);
       max_x = std::max(max_x, rx);
       min_y = std::min(min_y, ry);
       max_y = std::max(max_y, ry);
       min_z = std::min(min_z, p.z);
       max_z = std::max(max_z, p.z);
     }
 
     bb.length = max_x - min_x;
     bb.width = max_y - min_y;
     bb.height = max_z - min_z;
 
     float cx_local = 0.5f * (min_x + max_x);
     float cy_local = 0.5f * (min_y + max_y);
 
     bb.center_x = centroid[0] + (cx_local * cos_y - cy_local * sin_y);
     bb.center_y = centroid[1] + (cx_local * sin_y + cy_local * cos_y);
     bb.center_z = 0.5f * (min_z + max_z);
     bb.yaw = yaw;
 
     return bb;
   }
 
   // ==========================================================================
   // Classification
   // ==========================================================================
 
   struct ClusterFeatures {
     std::size_t num_points{0};
     double height{0.0};
     double min_z{0.0};
     Eigen::Vector3d centroid{Eigen::Vector3d::Zero()};
     struct BoundingBox {
       double length{0.0};
       double width{0.0};
       double height{0.0};
     } bounding_box;
     double volume{0.0};
     double aspect_ratio{0.0};
     double mean_height{0.0};
     double std_height{0.0};
     double point_density{0.0};
     double distance_from_origin{0.0};
     double linearity{0.0};
     double planarity{0.0};
     double sphericity{1.0};
   };
 
   ClusterFeatures extractClusterFeatures(const std::shared_ptr<PointCloudT>& cluster)
   {
     ClusterFeatures f;
     if (!cluster || cluster->empty()) return f;
 
     f.num_points = cluster->size();
 
     double min_x = std::numeric_limits<double>::max();
     double min_y = std::numeric_limits<double>::max();
     double min_z = std::numeric_limits<double>::max();
     double max_x = -std::numeric_limits<double>::max();
     double max_y = -std::numeric_limits<double>::max();
     double max_z = -std::numeric_limits<double>::max();
 
     double sum_x = 0.0, sum_y = 0.0, sum_z = 0.0;
     for (const auto& p : *cluster) {
       sum_x += p.x;
       sum_y += p.y;
       sum_z += p.z;
       min_x = std::min(min_x, static_cast<double>(p.x));
       min_y = std::min(min_y, static_cast<double>(p.y));
       min_z = std::min(min_z, static_cast<double>(p.z));
       max_x = std::max(max_x, static_cast<double>(p.x));
       max_y = std::max(max_y, static_cast<double>(p.y));
       max_z = std::max(max_z, static_cast<double>(p.z));
     }
 
     const double n = static_cast<double>(f.num_points);
     f.centroid = Eigen::Vector3d(sum_x / n, sum_y / n, sum_z / n);
     f.distance_from_origin = f.centroid.norm();
 
     f.bounding_box.length = max_x - min_x;
     f.bounding_box.width = max_y - min_y;
     f.bounding_box.height = max_z - min_z;
     f.height = f.bounding_box.height;
     f.min_z = min_z;
     f.volume = f.bounding_box.length * f.bounding_box.width * f.bounding_box.height;
     f.aspect_ratio = (f.bounding_box.width > 0.0) ? (f.bounding_box.length / f.bounding_box.width) : 0.0;
 
     f.mean_height = sum_z / n;
     double sum_sq_diff = 0.0;
     for (const auto& p : *cluster) {
       const double diff = p.z - f.mean_height;
       sum_sq_diff += diff * diff;
     }
     f.std_height = std::sqrt(sum_sq_diff / n);
 
     f.point_density = (f.volume > 0.0) ? (n / f.volume) : 0.0;
 
     // PCA-based shape features
     try {
       Eigen::MatrixXd centered_points(f.num_points, 3);
       for (std::size_t i = 0; i < f.num_points; ++i) {
         const auto& p = (*cluster)[i];
         centered_points(static_cast<Eigen::Index>(i), 0) = p.x - f.centroid[0];
         centered_points(static_cast<Eigen::Index>(i), 1) = p.y - f.centroid[1];
         centered_points(static_cast<Eigen::Index>(i), 2) = p.z - f.centroid[2];
       }
 
       if (f.num_points > 1) {
         Eigen::Matrix3d cov = (centered_points.transpose() * centered_points) / (n - 1);
         Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov);
         if (es.info() == Eigen::Success) {
           Eigen::Vector3d evals = es.eigenvalues();
           std::vector<double> v = {evals[0], evals[1], evals[2]};
           std::sort(v.begin(), v.end(), std::greater<double>());
 
           double lambda1 = std::max(v[0], 0.0) + 1e-10;
           double lambda2 = std::max(v[1], 0.0) + 1e-10;
           double lambda3 = std::max(v[2], 0.0) + 1e-10;
 
           f.linearity = (lambda1 - lambda2) / lambda1;
           f.planarity = (lambda2 - lambda3) / lambda1;
           f.sphericity = lambda3 / lambda1;
         }
       }
     } catch (...) {
       // Keep defaults
     }
 
     return f;
   }
 
   bool classifyPersonRuleBased(const ClusterFeatures& f)
   {
     if (f.num_points == 0) return false;
     if (f.distance_from_origin > max_detection_distance_person_) return false;
 
     const bool height_valid = (0.8 <= f.height && f.height <= 2.5);
     const double centroid_height = f.centroid[2];
     const bool centroid_height_valid = (0.3 <= centroid_height && centroid_height <= 2.2);
     const bool volume_valid = (0.05 <= f.volume && f.volume <= 6.0);
 
     std::vector<double> dims = {f.bounding_box.length, f.bounding_box.width, f.bounding_box.height};
     std::sort(dims.begin(), dims.end(), std::greater<double>());
     const bool height_is_largest = (f.bounding_box.height == dims[0]);
     const bool height_is_significant = (f.bounding_box.height >= dims[1] * 0.6);
 
     const bool point_count_valid = (20 <= f.num_points && f.num_points <= 3000);
     const bool density_valid = (50 <= f.point_density && f.point_density <= 60000);
 
     const double width_length_avg = (f.bounding_box.width + f.bounding_box.length) / 2.0;
     const double height_ratio = (width_length_avg > 0.0) ? (f.bounding_box.height / width_length_avg) : 0.0;
     const bool vertical_orientation = (height_ratio >= 0.8);
 
     const double min_width = std::min(f.bounding_box.width, f.bounding_box.length);
     const double max_width = std::max(f.bounding_box.width, f.bounding_box.length);
     const bool min_width_valid = (min_width >= 0.25 && min_width <= 0.75);
     const bool max_width_valid = (max_width >= 0.35 && max_width <= 0.75);
 
     const double footprint_area = f.bounding_box.width * f.bounding_box.length;
     const bool footprint_valid = (0.15 <= footprint_area && footprint_area <= 0.50);
 
     const double width_length_ratio = (min_width > 0.0) ? (max_width / min_width) : 100.0;
     const bool width_length_valid = (width_length_ratio <= 2.0);
 
     const bool shape_valid = (f.planarity < 0.75 && f.sphericity > 0.15);
 
     std::vector<bool> critical = {height_valid, height_is_significant, min_width_valid,
                                    max_width_valid, footprint_valid, width_length_valid};
     const bool all_critical_pass = std::all_of(critical.begin(), critical.end(), [](bool v) { return v; });
 
     std::vector<bool> important = {centroid_height_valid, volume_valid, point_count_valid,
                                     density_valid, shape_valid, vertical_orientation, height_is_largest};
     const int important_passed = static_cast<int>(std::count(important.begin(), important.end(), true));
 
     return all_critical_pass && (important_passed >= 4);
   }
 
   ClassificationResult classifyCluster(const std::shared_ptr<PointCloudT>& cluster, const OrientedBBox2D& bb)
   {
     ClassificationResult r{"unknown", 0.3f};
 
     ClusterFeatures f = extractClusterFeatures(cluster);
 
     // Rule-based person classifier
     if (classifyPersonRuleBased(f)) {
       r.label = "pedestrian";
       r.confidence = 0.7f;
       return r;
     }
 
     // Rule-based car classifier
     if (f.num_points > 0 && f.distance_from_origin <= max_detection_distance_person_) {
       const bool is_far = f.distance_from_origin > strict_distance_threshold_person_;
 
       const double footprint_area = f.bounding_box.width * f.bounding_box.length;
       const double length_width_ratio = (f.bounding_box.width > 0.0) ? (f.bounding_box.length / f.bounding_box.width) : 0.0;
       const double height_length_ratio = (f.bounding_box.length > 0.0) ? (f.bounding_box.height / f.bounding_box.length) : 0.0;
       const double height_width_ratio = (f.bounding_box.width > 0.0) ? (f.bounding_box.height / f.bounding_box.width) : 100.0;
       const double volume_footprint_ratio = (footprint_area > 0.0) ? (f.volume / footprint_area) : 0.0;
 
       const bool height_valid = (1.0 <= f.height && f.height <= 2.2);
       const double centroid_height = f.centroid[2];
       const bool centroid_height_valid = (0.2 <= centroid_height && centroid_height <= 1.2);
       const bool ground_contact_valid = (f.min_z <= 0.3);
       const bool volume_valid = (2.0 <= f.volume && f.volume <= 55.0);
 
       std::vector<double> dims = {f.bounding_box.length, f.bounding_box.width, f.bounding_box.height};
       std::sort(dims.begin(), dims.end(), std::greater<double>());
       const bool length_is_largest = (f.bounding_box.length == dims[0]);
 
       const bool min_length_valid = (f.bounding_box.length >= 2.8);
       const bool max_length_valid = (f.bounding_box.length < 7.0);
       const bool width_valid = (1.5 <= f.bounding_box.width && f.bounding_box.width <= 2.4);
       const bool elongated_valid = (length_width_ratio >= 1.6);
       const bool point_count_valid = (250 <= f.num_points && f.num_points <= 18000);
       const bool density_valid = (40 <= f.point_density && f.point_density <= 25000);
 
       bool footprint_valid = is_far ? (4.5 <= footprint_area && footprint_area <= 14.0)
                                      : (3.5 <= footprint_area && footprint_area <= 16.0);
 
       const bool low_profile_valid = (height_length_ratio <= 0.65);
       const bool shape_valid = (f.planarity > 0.2);
       const bool not_too_tall = (height_width_ratio <= 1.5);
       const bool volume_proportional = (0.7 <= volume_footprint_ratio && volume_footprint_ratio <= 2.5);
       const bool max_height_valid = (f.bounding_box.height <= 2.2);
 
       const bool not_a_truck = (f.bounding_box.length < 7.0) &&
                                !(f.bounding_box.width >= 1.8 && footprint_area >= 12.0);
 
       std::vector<bool> critical_rules = {height_valid, length_is_largest, min_length_valid, elongated_valid,
                                            footprint_valid, width_valid, ground_contact_valid, not_a_truck};
       const bool all_critical_pass = std::all_of(critical_rules.begin(), critical_rules.end(), [](bool v) { return v; });
 
       std::vector<bool> important_rules = {centroid_height_valid, volume_valid, max_length_valid, point_count_valid,
                                             density_valid, low_profile_valid, shape_valid, not_too_tall,
                                             volume_proportional, max_height_valid};
       const int important_passed = static_cast<int>(std::count(important_rules.begin(), important_rules.end(), true));
 
       const bool is_car = all_critical_pass && ((is_far && important_passed >= 7) || (!is_far && important_passed >= 6));
 
       if (is_car) {
         r.label = "car";
         r.confidence = 0.7f;
         return r;
       }
     }
 
     // Fallback size-based rules
     if (bb.length > 2.5f && bb.length < 8.0f && bb.width > 2.05f && bb.width < 3.65f && bb.height > 1.65f && bb.height < 3.0f) {
       r.label = "truck";
       r.confidence = 0.7f;
     } else if (bb.length > 1.5f && bb.length < 2.0f && bb.width > 0.4f && bb.width < 0.8f && bb.height > 0.9f && bb.height < 1.4f) {
       r.label = "bicycle";
       r.confidence = 0.7f;
     } else if (bb.length > 1.8f && bb.length < 2.5f && bb.width > 0.7f && bb.width < 1.0f && bb.height > 1.0f && bb.height < 1.5f) {
       r.label = "motorcycle";
       r.confidence = 0.7f;
     } else if (bb.length > 7.0f && bb.length < 16.0f && bb.width > 0.5f && bb.width < 3.0f && bb.height > 2.5f && bb.height < 4.0f) {
       r.label = "semi_truck";
       r.confidence = 0.7f;
     } else if (bb.length > 8.0f && bb.length < 14.0f && bb.width > 2.2f && bb.width < 3.0f && bb.height > 2.8f && bb.height < 4.2f) {
       r.label = "bus";
       r.confidence = 0.7f;
     } else if (bb.length > 15.0f && bb.length < 25.0f && bb.width > 0.5f && bb.width < 3.2f && bb.height > 3.5f && bb.height < 5.0f) {
       r.label = "train";
       r.confidence = 0.7f;
     }
 
     return r;
   }
 };
 
 // ============================================================================
 // Main
 // ============================================================================
 
 int main(int argc, char** argv)
 {
   rclcpp::init(argc, argv);
   rclcpp::spin(std::make_shared<AdaptiveDBSCANNode>());
   rclcpp::shutdown();
   return 0;
 }