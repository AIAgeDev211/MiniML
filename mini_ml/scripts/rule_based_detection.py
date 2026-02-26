#!/usr/bin/env python3
import time
import json
import math
import multiprocessing
import concurrent.futures
import numpy as np

# ROS2 imports
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.parameter import Parameter
from rcl_interfaces.msg import SetParametersResult
from builtin_interfaces.msg import Duration

# Messages
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import Marker, MarkerArray
from metroml_msgs.msg import DetectedObject, DetectedObjectArrayStamped
import os
import json

# PointCloud2 utilities
try:
    import ros2_numpy as rnp
except Exception:
    rnp = None
from sensor_msgs_py import point_cloud2 as pc2

# Math helpers
import tf_transformations as tft  # available via 'sudo apt install ros-$ROSDISTRO-tf-transformations'

# ML / clustering
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
import hdbscan

try:
    import pyinstrument
except Exception:
    pass

DEBUG = False
num_cores = multiprocessing.cpu_count()


# ------------------------------------------------------------------------------
# PointCloud2 -> NumPy
# ------------------------------------------------------------------------------
def convert_cloud_from_ros_to_numpy(point_cloud_ros: PointCloud2):
    try:
        if rnp is not None:
            # Fastest: returns structured array; we map to (N,3)
            pc_array = rnp.numpify(point_cloud_ros)
            xyz = np.zeros((pc_array.shape[0], 3), dtype=np.float32)
            xyz[:, 0] = pc_array['x']
            xyz[:, 1] = pc_array['y']
            xyz[:, 2] = pc_array['z']
            return xyz
        else:
            # Fallback to generator (slower)
            pts = np.array(
                list(pc2.read_points(point_cloud_ros, field_names=('x', 'y', 'z'), skip_nans=True)),
                dtype=np.float32,
            )
            if pts.ndim == 1:
                pts = pts.reshape((-1, 3))
            return pts
    except Exception as e:
        raise RuntimeError(f"Failed to convert PointCloud2 to NumPy: {e}")


# ------------------------------------------------------------------------------
# Passthrough filter (NumPy)
# ------------------------------------------------------------------------------
def apply_passthrough_filter(params, point_cloud):
    # convert point cloud to a numpy array
    pts = np.array(point_cloud, dtype=np.float32)
    # define the passthrough filter conditions
    valid_x_range = (pts[:,0] >= params['x_min']) & (pts[:,0] <= params['x_max'])
    valid_y_range = (pts[:,1] >= params['y_min']) & (pts[:,1] <= params['y_max'])
    valid_z_range = (pts[:,2] >= params['z_min']) & (pts[:,2] <= params['z_max'])
    # return points with valid (x, y, z) ranges
    return pts[valid_x_range & valid_y_range & valid_z_range]


# ------------------------------------------------------------------------------
# Voxel Grid Downsampling (NumPy)
# ------------------------------------------------------------------------------
def downsample_with_numpy(point_cloud, voxel_size: float):
    # convert point cloud to a numpy array
    pts = np.asarray(point_cloud, dtype=np.float32)
    # skip empty pointclouds
    if pts.shape[0] == 0:
        return pts
    # map points to voxel indices
    voxel_indices = np.floor(pts / voxel_size).astype(np.int32)
    # find unique voxels and inverse mapping
    uniq, inv, counts = np.unique(voxel_indices, axis=0, return_inverse=True, return_counts=True)
    # accumulate sums for each voxel
    sums = np.zeros((uniq.shape[0], 3), dtype=np.float64)
    np.add.at(sums, inv, pts)
    # compute centroids
    centroids = (sums / counts[:, None]).astype(np.float32)
    # return centroids
    return centroids

# ------------------------------------------------------------------------------
# Clustering
# ------------------------------------------------------------------------------
def cluster_point_cloud(point_cloud, params, method="hdbscan", eps=0.5, min_samples=5):
    if method == "hdbscan":
        if point_cloud.shape[0] == 0:
            return np.array([])
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=params["hdbscan_min_cluster_size"],
            min_samples=params["hdbscan_min_samples"],
            algorithm="best",
            metric="l2",
            core_dist_n_jobs=num_cores,
            cluster_selection_epsilon=eps,
        )
        clusterer.fit(point_cloud)
        return clusterer.labels_
    elif method == "dbscan":
        db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
        db.fit(point_cloud)
        return db.labels_
    else:
        return cluster_point_cloud(point_cloud, params, method="hdbscan")


# ------------------------------------------------------------------------------
# Ground-aligned bounding box via PCA
# ------------------------------------------------------------------------------
def fit_bounding_box(points):
    if len(points) < 2:
        centroid = np.mean(points, axis=0)
        mins = points.min(axis=0)
        maxs = points.max(axis=0)
        dims = maxs - mins
        quat = [0, 0, 0, 1]
        return centroid, dims, quat, 1.0

    z_min = np.min(points[:, 2])
    z_max = np.max(points[:, 2])
    height = z_max - z_min

    xy = points[:, :2]
    centroid_xy = np.mean(xy, axis=0)
    centered_xy = xy - centroid_xy

    pca_2d = PCA(n_components=2)
    pca_2d.fit(centered_xy)
    
    # PCA Instability check
    ev = pca_2d.explained_variance_
    eigenvalue_ratio = ev[0] / ev[1] if ev[1] > 1e-5 else 100.0
    
    principal_axes_2d = pca_2d.components_
    major_axis = principal_axes_2d[0]

    angle = math.atan2(major_axis[1], major_axis[0])

    c = math.cos(-angle)
    s = math.sin(-angle)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    rotated_xy = (R @ centered_xy.T).T

    min_x = np.min(rotated_xy[:, 0])
    max_x = np.max(rotated_xy[:, 0])
    min_y = np.min(rotated_xy[:, 1])
    max_y = np.max(rotated_xy[:, 1])

    length = max_x - min_x
    width = max_y - min_y

    center_x = 0.5 * (max_x + min_x)
    center_y = 0.5 * (max_y + min_y)

    c2 = math.cos(angle)
    s2 = math.sin(angle)
    R_inv = np.array([[c2, -s2], [s2, c2]], dtype=np.float32)
    unrotated_center_xy = (R_inv @ np.array([center_x, center_y])) + centroid_xy

    z_center = 0.5 * (z_min + z_max)
    centroid_3d = np.array([unrotated_center_xy[0], unrotated_center_xy[1], z_center])

    quat_z = tft.quaternion_about_axis(angle, (0, 0, 1))

    if width > length:
        length, width = width, length
        angle_plus90 = angle + math.pi / 2.0
        quat_z = tft.quaternion_about_axis(angle_plus90, (0, 0, 1))

    dims = np.array([length, width, height], dtype=np.float32)
    return centroid_3d, dims, quat_z, eigenvalue_ratio


def geometric_upsampling(points, dims):
    """
    Adds synthetic points along inferred planes (L/W/H) to meet DL density requirements.
    """
    if len(points) >= 10:
        return points
    
    l, w, h = dims
    centroid = np.mean(points, axis=0)
    
    # Create 8 corners of the bounding box as synthetic points
    corners = []
    for dx in [-l/2, l/2]:
        for dy in [-w/2, w/2]:
            for dz in [-h/2, h/2]:
                corners.append(centroid + [dx, dy, dz])
    
    return np.vstack([points, np.array(corners)])


# ------------------------------------------------------------------------------
# Classification helpers
# ------------------------------------------------------------------------------
def calculate_rule_confidence(l, w, h, target_lwh):
    """
    Calculates a geometric fit score between 0 and 1.
    """
    tl, tw, th = target_lwh
    # Simple ratio matching
    score_l = 1.0 - min(1.0, abs(l - tl) / tl)
    score_w = 1.0 - min(1.0, abs(w - tw) / tw)
    score_h = 1.0 - min(1.0, abs(h - th) / th)
    return (score_l + score_w + score_h) / 3.0

def load_dynamic_rules(path="/etc/metrolla/new_classifications.json"):
    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except Exception:
            return None
    return None

def get_class_name(label, meta_label):
    if label == DetectedObject.PEDESTRIAN:
        if meta_label == "bicycle":
            return "bicycle"
        elif meta_label == "motorcycle":
            return "motorcycle"
        return "pedestrian"
    elif label == DetectedObject.CAR:
        if meta_label == DetectedObject.TRUCK:
            return "truck"
        elif meta_label == "semi_truck":
            return "semi_truck"
        elif meta_label == "bus":
            return "bus"
        elif meta_label == "train":
            return "train"
        return "car"
    return "unknown"


def extract_detections(cloud, labels, params):
    unique_labels = np.unique(labels)
    results = (get_detections(cloud, labels, lbl, params) for lbl in unique_labels)
    detections = [x for x in results if x is not None]

    enabled = [c.lower() for c in params.get("detection_classes", [])]
    if not enabled:
        return detections

    filtered = []
    for det, cluster_pts, ev_ratio in detections:
        class_name = get_class_name(det.label, getattr(det, 'meta_label', None))
        if class_name.lower() in enabled:
            filtered.append((det, cluster_pts, ev_ratio))
    return filtered


def get_detections(cloud, labels, label, params):
    # Load dynamic rules if available
    dyn_rules = load_dynamic_rules()
    
    # Base thresholds (could be updated by dyn_rules in a more complex impl)
    CAR_MIN_LWH = (2.5, 1.3, 1.0)
    CAR_MAX_LWH = (4.85, 3.0, 2.0)
    CAR_TARGET = (4.0, 1.8, 1.5)

    PEDESTRIAN_MIN_LWH = (0.2, 0.2, 1.25)
    PEDESTRIAN_MAX_LWH = (1.1, 0.85, 1.86)
    PEDESTRIAN_TARGET = (0.5, 0.5, 1.7)

    TRUCK_MIN_LWH = (2.5, 2.05, 1.65)
    TRUCK_MAX_LWH = (8.0, 3.65, 3.0)
    TRUCK_TARGET = (6.0, 2.5, 2.5)

    BICYCLE_MIN_LWH = (1.5, 0.4, 0.9)
    BICYCLE_MAX_LWH = (2.0, 0.8, 1.4)
    BICYCLE_TARGET = (1.7, 0.6, 1.2)

    MOTORCYCLE_MIN_LWH = (1.8, 0.7, 1.0)
    MOTORCYCLE_MAX_LWH = (2.5, 1.0, 1.5)
    MOTORCYCLE_TARGET = (2.1, 0.8, 1.3)

    SEMI_TRUCK_MIN_LWH = (7.0, 2.5, 2.5)
    SEMI_TRUCK_MAX_LWH = (16.0, 3.0, 4.0)
    SEMI_TRUCK_TARGET = (12.0, 2.6, 3.5)

    BUS_MIN_LWH = (8.0, 2.5, 2.8)
    BUS_MAX_LWH = (14.0, 3.0, 4.2)
    BUS_TARGET = (11.0, 2.6, 3.5)

    TRAIN_MIN_LWH = (15.0, 2.5, 3.5)
    TRAIN_MAX_LWH = (25.0, 3.2, 5.0)
    TRAIN_TARGET = (20.0, 3.0, 4.0)

    max_cluster_min_z = params["max_cluster_min_z"]

    if label == -1:
        return

    cluster_pts = cloud[labels == label]
    if len(cluster_pts) < 3:
        return

    if cluster_pts[:, 2].min() > max_cluster_min_z:
        return

    centroid, dims, quat, eigenvalue_ratio = fit_bounding_box(cluster_pts)
    l, w, h = dims

    obj = DetectedObject()
    obj.pose.position.x = float(centroid[0])
    obj.pose.position.y = float(centroid[1])
    obj.pose.position.z = float(centroid[2])
    obj.pose.orientation.x = float(quat[0])
    obj.pose.orientation.y = float(quat[1])
    obj.pose.orientation.z = float(quat[2])
    obj.pose.orientation.w = float(quat[3])
    obj.scale.x = float(l)
    obj.scale.y = float(w)
    obj.scale.z = float(h)
    obj.length = float(l)
    
    # Default tags
    obj.source = DetectedObject.SOURCE_RULES
    obj.dl_trigger_reason = DetectedObject.TRIGGER_NONE
    obj.score = 0.0

    if (PEDESTRIAN_MIN_LWH[0] <= l <= PEDESTRIAN_MAX_LWH[0] and
        PEDESTRIAN_MIN_LWH[1] <= w <= PEDESTRIAN_MAX_LWH[1] and
        PEDESTRIAN_MIN_LWH[2] <= h <= PEDESTRIAN_MAX_LWH[2]):
        obj.label = DetectedObject.PEDESTRIAN
        obj.score = calculate_rule_confidence(l, w, h, PEDESTRIAN_TARGET)
        return obj, cluster_pts, eigenvalue_ratio

    if (CAR_MIN_LWH[0] <= l <= CAR_MAX_LWH[0] and
        CAR_MIN_LWH[1] <= w <= CAR_MAX_LWH[1] and
        CAR_MIN_LWH[2] <= h <= CAR_MAX_LWH[2]):
        obj.label = DetectedObject.CAR
        obj.score = calculate_rule_confidence(l, w, h, CAR_TARGET)
        return obj, cluster_pts, eigenvalue_ratio

    if (TRUCK_MIN_LWH[0] <= l <= TRUCK_MAX_LWH[0] and
        TRUCK_MIN_LWH[1] <= w <= TRUCK_MAX_LWH[1] and
        TRUCK_MIN_LWH[2] <= h <= TRUCK_MAX_LWH[2]):
        obj.label = DetectedObject.CAR
        obj.meta_label = DetectedObject.TRUCK
        obj.score = calculate_rule_confidence(l, w, h, TRUCK_TARGET)
        return obj, cluster_pts, eigenvalue_ratio

    if (BICYCLE_MIN_LWH[0] <= l <= BICYCLE_MAX_LWH[0] and
        BICYCLE_MIN_LWH[1] <= w <= BICYCLE_MAX_LWH[1] and
        BICYCLE_MIN_LWH[2] <= h <= BICYCLE_MAX_LWH[2]):
        obj.label = DetectedObject.CYCLIST
        obj.meta_label = DetectedObject.BICYCLE
        obj.score = calculate_rule_confidence(l, w, h, BICYCLE_TARGET)
        return obj, cluster_pts, eigenvalue_ratio

    if (MOTORCYCLE_MIN_LWH[0] <= l <= MOTORCYCLE_MAX_LWH[0] and
        MOTORCYCLE_MIN_LWH[1] <= w <= MOTORCYCLE_MAX_LWH[1] and
        MOTORCYCLE_MIN_LWH[2] <= h <= MOTORCYCLE_MAX_LWH[2]):
        obj.label = DetectedObject.CYCLIST
        obj.meta_label = DetectedObject.MOTORCYCLE
        obj.score = calculate_rule_confidence(l, w, h, MOTORCYCLE_TARGET)
        return obj, cluster_pts, eigenvalue_ratio

    if (SEMI_TRUCK_MIN_LWH[0] <= l <= SEMI_TRUCK_MAX_LWH[0] and
        SEMI_TRUCK_MIN_LWH[1] <= w <= SEMI_TRUCK_MAX_LWH[1] and
        SEMI_TRUCK_MIN_LWH[2] <= h <= SEMI_TRUCK_MAX_LWH[2]):
        obj.label = DetectedObject.CAR
        obj.meta_label = DetectedObject.SEMI_TRUCK
        obj.score = calculate_rule_confidence(l, w, h, SEMI_TRUCK_TARGET)
        return obj, cluster_pts, eigenvalue_ratio

    if (BUS_MIN_LWH[0] <= l <= BUS_MAX_LWH[0] and
        BUS_MIN_LWH[1] <= w <= BUS_MAX_LWH[1] and
        BUS_MIN_LWH[2] <= h <= BUS_MAX_LWH[2]):
        obj.label = DetectedObject.CAR
        obj.meta_label = DetectedObject.BUS
        obj.score = calculate_rule_confidence(l, w, h, BUS_TARGET)
        return obj, cluster_pts, eigenvalue_ratio

    if (TRAIN_MIN_LWH[0] <= l <= TRAIN_MAX_LWH[0] and
        TRAIN_MIN_LWH[1] <= w <= TRAIN_MAX_LWH[1] and
        TRAIN_MIN_LWH[2] <= h <= TRAIN_MAX_LWH[2]):
        obj.label = DetectedObject.CAR
        obj.meta_label = DetectedObject.TRAIN
        obj.score = calculate_rule_confidence(l, w, h, TRAIN_TARGET)
        return obj

    # Fallback/Uncertain: If not matched but has some size, still return with 0 score
    # so the uncertainty gatekeeper can see it.
    if l > 0.1 and w > 0.1 and h > 0.1:
        obj.label = 255 # UNKNOWN
        obj.score = 0.1 # Very low
        return obj

    return


# ------------------------------------------------------------------------------
# Visualization
# ------------------------------------------------------------------------------
def create_cluster_debug_marker_array(point_cloud, labels, header):
    ma = MarkerArray()
    del_marker = Marker()
    del_marker.header = header
    del_marker.action = Marker.DELETEALL
    del_marker.id = 0
    ma.markers.append(del_marker)

    unique_labels = np.unique(labels)
    marker_id = 1
    for lbl in unique_labels:
        if lbl == -1:
            continue
        clust = point_cloud[labels == lbl]
        if len(clust) < 3:
            continue

        centroid, dims, quat = fit_bounding_box(clust)
        m = Marker()
        m.header = header
        m.ns = "clusters_debug"
        m.id = marker_id
        m.type = Marker.CUBE
        m.action = Marker.ADD
        m.pose.position.x = float(centroid[0])
        m.pose.position.y = float(centroid[1])
        m.pose.position.z = float(centroid[2])
        m.pose.orientation.x = float(quat[0])
        m.pose.orientation.y = float(quat[1])
        m.pose.orientation.z = float(quat[2])
        m.pose.orientation.w = float(quat[3])
        m.scale.x = float(dims[0])
        m.scale.y = float(dims[1])
        m.scale.z = float(dims[2])
        m.color.r = 1.0
        m.color.g = 0.6
        m.color.b = 0.0
        m.color.a = 0.3
        m.lifetime = Duration(sec=1)
        ma.markers.append(m)

        text_marker = Marker()
        text_marker.header = header
        text_marker.ns = "clustering_text"
        text_marker.id = marker_id + 10001
        text_marker.type = Marker.TEXT_VIEW_FACING
        text_marker.action = Marker.ADD
        text_marker.pose.position.x = m.pose.position.x
        text_marker.pose.position.y = m.pose.position.y
        text_marker.pose.position.z = m.pose.position.z + m.scale.z / 2.0 + 0.2
        text_marker.scale.x = 0.7
        text_marker.scale.y = 0.7
        text_marker.scale.z = 0.7
        text_marker.color.r = 0.0
        text_marker.color.g = 1.0
        text_marker.color.b = 0.0
        text_marker.color.a = 1.0
        text_marker.lifetime = Duration(sec=1)
        text_marker.text = f"Z:{centroid[2]:.2f}, l:{m.scale.x:.2f}, w:{m.scale.y:.2f}, h:{m.scale.z:.2f}"
        ma.markers.append(text_marker)

        marker_id += 1
    return ma


def create_detection_markers(detections, header):
    ma = MarkerArray()
    kill = Marker()
    kill.header = header
    kill.action = Marker.DELETEALL
    kill.id = 0
    ma.markers.append(kill)

    idx = 1
    for det in detections:
        box_marker = Marker()
        box_marker.header = header
        box_marker.ns = "detections"
        box_marker.id = idx
        box_marker.type = Marker.CUBE
        box_marker.action = Marker.ADD
        box_marker.pose = det.pose
        box_marker.scale = det.scale

        if det.label == det.PEDESTRIAN:
            box_marker.color.r = 1.0
            box_marker.color.g = 0.0
            box_marker.color.b = 0.0
        else:
            box_marker.color.r = 0.0
            box_marker.color.g = 0.8
            box_marker.color.b = 1.0
        box_marker.color.a = 0.4
        box_marker.lifetime = Duration(sec=1)
        ma.markers.append(box_marker)

        text_marker = Marker()
        text_marker.header = header
        text_marker.ns = "detections_text"
        text_marker.id = idx + 10000
        text_marker.type = Marker.TEXT_VIEW_FACING
        text_marker.action = Marker.ADD
        text_marker.pose.position.x = det.pose.position.x
        text_marker.pose.position.y = det.pose.position.y
        text_marker.pose.position.z = det.pose.position.z + det.scale.z / 2.0 + 0.2
        text_marker.scale.z = 0.5
        text_marker.color.r = 1.0
        text_marker.color.g = 1.0
        text_marker.color.b = 1.0
        text_marker.color.a = 1.0
        text_marker.lifetime = Duration(sec=1)
        text_marker.text = f"ID:{idx}, label:{det.label}"
        ma.markers.append(text_marker)

        idx += 1

    return ma


# ------------------------------------------------------------------------------
# Node
# ------------------------------------------------------------------------------
class MLDetectorNode(Node):
    def __init__(self):
        super().__init__("ml_detector_node")

        # Declare + load ROS2 parameters
        self.params = self.declare_and_get_params()

        # QoS for sensor data
        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        # Publishers
        self.detection_pub = self.create_publisher(
            DetectedObjectArrayStamped, self.params["detected_objects_topic"], 10
        )
        self.raw_cluster_pub = self.create_publisher(
            DetectedObjectArrayStamped, "/metroml/rules/raw_clusters", 10
        )
        self.hybrid_input_pub = self.create_publisher(
            PointCloud2, "/metroml/hybrid/input", 10
        )
        self.detection_markers_pub = self.create_publisher(
            MarkerArray, self.params["detected_object_markers_topic"], 10
        )
        self.debug_cluster_pub = self.create_publisher(
            MarkerArray, self.params["cluster_markers_topic"], 10
        )
        self.point_cloud_pub = self.create_publisher(
            PointCloud2, self.params["out_cloud_topic"], qos_sensor
        )

        # Subscriber
        self.subscription = self.create_subscription(
            PointCloud2, self.params["cloud_topic"], self.cloud_callback_threaded, qos_sensor
        )

        # Frame skip
        self.frame_skip = int(self._get_param_with_default("frame_skip", 3))
        self._frame_ctr = 0

        # Live parameter update callback
        self.add_on_set_parameters_callback(self.on_param_update)

        self.get_logger().info("ml_detector_node (ROS2) is running...")

    # Helper to read param with default, while also declaring if needed
    def _get_param_with_default(self, name, default):
        if not self.has_parameter(name):
            self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def declare_and_get_params(self):
        defaults = {
            "frame_skip": 3,
            "clustering_method": "hdbscan",
            "use_voxel_downsample": True,
            "debug_visualization": True,
            "cloud_topic": "/ground_segmentation/nonground",
            "detected_objects_topic": "/metroml/detected_objects",
            "detected_object_markers_topic": "/metroml/detected_object_markers",
            "cluster_markers_topic": "/metroml/cluster_markers",
            "out_cloud_topic": "/metroml/source_cloud",

            # runtime tunables (formerly dynamic_reconfigure)
            "hdbscan_min_cluster_size": 15,
            "hdbscan_min_samples": 2,
            "dbscan_eps": 0.5,
            "dbscan_min_samples": 5,
            "dbscan_eps_far": 1.0,
            "dbscan_min_samples_far": 8,
            "split_distance_threshold": 25.0,
            "voxel_size": 0.2,
            "max_cluster_min_z": 0.5,

            # passthrough limits
            "filter_x_min": -50.0, "filter_x_max": 50.0,
            "filter_y_min": -50.0, "filter_y_max": 50.0,
            "filter_z_min": -3.0,  "filter_z_max": 3.0,

            # detection class toggles (replaces checkboxes)
            "enable_car": True,
            "enable_pedestrian": True,
            "enable_truck": True,
            "enable_bicycle": True,
            "enable_motorcycle": True,
            "enable_semi_truck": True,
            "enable_bus": True,
            "enable_train": False,
        }
        for k, v in defaults.items():
            self.declare_parameter(k, v)

        params = {k: self.get_parameter(k).value for k in defaults.keys()}
        params["detection_classes"] = self._build_detection_class_list(params)

        self.get_logger().info("Loaded parameters:\n" + json.dumps(params, indent=2))
        return params

    def _build_detection_class_list(self, params_dict):
        classes = []
        if params_dict.get("enable_car"): classes.append("car")
        if params_dict.get("enable_pedestrian"): classes.append("pedestrian")
        if params_dict.get("enable_truck"): classes.append("truck")
        if params_dict.get("enable_bicycle"): classes.append("bicycle")
        if params_dict.get("enable_motorcycle"): classes.append("motorcycle")
        if params_dict.get("enable_semi_truck"): classes.append("semi_truck")
        if params_dict.get("enable_bus"): classes.append("bus")
        if params_dict.get("enable_train"): classes.append("train")
        return classes

    # Live ROS2 parameter update
    def on_param_update(self, params):
        for p in params:
            self.params[p.name] = p.value
        # ensure detection classes reflect toggles
        self.params["detection_classes"] = self._build_detection_class_list(self.params)
        # frame_skip could be changed at runtime
        self.frame_skip = int(self.params.get("frame_skip", self.frame_skip))
        self.get_logger().info(f"Updated params: {[ (p.name, p.value) for p in params ]}")
        return SetParametersResult(successful=True)

    # Deterministic throttling
    def cloud_callback_threaded(self, msg: PointCloud2):
        self._frame_ctr = (self._frame_ctr + 1) % max(1, int(self.frame_skip))
        if self._frame_ctr != 0:
            return
        self.cloud_callback(msg)

    def recenter_and_publish_cluster(self, cluster_pts, header):
        if len(cluster_pts) == 0:
            return
        
        centroid = np.mean(cluster_pts, axis=0)
        # Re-center so its center is at (0, 0, 0)
        centered_pts = cluster_pts - centroid
        
        # PointPillars expects XYZ
        pc_msg = pc2.create_cloud_xyz32(header, centered_pts[:, :3])
        self.hybrid_input_pub.publish(pc_msg)

    def cloud_callback(self, msg: PointCloud2):
        overall_start = time.time()
        try:
            pc = convert_cloud_from_ros_to_numpy(msg)
        except Exception as e:
            self.get_logger().warn(str(e))
            return

        self.get_logger().debug(f"time to convert: {time.time() - overall_start:.3f}s")
        if pc is None or len(pc) == 0:
            return

        # 1) Passthrough
        pc = apply_passthrough_filter(self.params, pc)
        if len(pc) == 0:
            return

        # 2) Voxel grid
        if bool(self.params["use_voxel_downsample"]):
            pc = downsample_with_numpy(pc, float(self.params["voxel_size"]))
        if len(pc) == 0:
            return

        # 3) Clustering
        method = str(self.params["clustering_method"])
        if method == "dbscan":
            sensor_origin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            dist = np.linalg.norm(pc - sensor_origin, axis=1)
            near_mask = dist < float(self.params["split_distance_threshold"])
            pc_near = pc[near_mask]
            pc_far = pc[~near_mask]

            with concurrent.futures.ThreadPoolExecutor() as executor:
                f_near = executor.submit(
                    cluster_point_cloud, pc_near, self.params, "dbscan",
                    float(self.params["dbscan_eps"]), int(self.params["dbscan_min_samples"])
                )
                f_far = executor.submit(
                    cluster_point_cloud, pc_far, self.params, "dbscan",
                    float(self.params["dbscan_eps_far"]), int(self.params["dbscan_min_samples_far"])
                )
                lbl_near = f_near.result()
                lbl_far = f_far.result()

            detections = []
            if getattr(lbl_near, "size", 0) > 0:
                dn = extract_detections(pc_near, lbl_near, self.params)
                detections.extend(dn)
            if getattr(lbl_far, "size", 0) > 0:
                df = extract_detections(pc_far, lbl_far, self.params)
                detections.extend(df)

            if bool(self.params["debug_visualization"]):
                if len(pc_near) > 0 and len(pc_far) > 0 and lbl_near.size > 0 and lbl_far.size > 0:
                    combo_points = np.concatenate([pc_near, pc_far])
                    combo_labels = np.concatenate([lbl_near, lbl_far])
                else:
                    combo_points = pc
                    combo_labels = lbl_near if getattr(lbl_near, "size", 0) > 0 else lbl_far
                debug_markers = create_cluster_debug_marker_array(combo_points, combo_labels, msg.header)
                self.debug_cluster_pub.publish(debug_markers)

        else:
            labels = cluster_point_cloud(pc, self.params, method="hdbscan")
            detections = extract_detections(pc, labels, self.params)
            if bool(self.params["debug_visualization"]):
                debug_markers = create_cluster_debug_marker_array(pc, labels, msg.header)
                self.debug_cluster_pub.publish(debug_markers)

        # 4) Publish detections
        det_msg = DetectedObjectArrayStamped()
        det_msg.header = msg.header
        
        # Intern project topic: Publish all raw clusters and their confidence scores
        raw_msg = DetectedObjectArrayStamped()
        raw_msg.header = msg.header
        raw_msg.objects = [d[0] for d in detections]
        self.raw_cluster_pub.publish(raw_msg)
        
        # Uncertainty Gatekeeper: Filter detections for final output or DL trigger
        final_detections = []
        for det, cluster_pts, ev_ratio in detections:
            trigger_dl = False
            
            # Geometric Upsampling for sparse clusters
            cluster_pts = geometric_upsampling(cluster_pts, [det.scale.x, det.scale.y, det.scale.z])

            # High confidence -> Keep as SOURCE_RULES
            if det.score > 0.7:
                final_detections.append(det)
            # Uncertain (Low but valid) -> Flag for DL
            elif 0.3 <= det.score <= 0.7:
                det.dl_trigger_reason = DetectedObject.TRIGGER_LOW_CONFIDENCE
                trigger_dl = True
            
            # PCA Instability check
            if ev_ratio > 10.0:
                det.dl_trigger_reason = DetectedObject.TRIGGER_AMBIGUOUS_GEOMETRY
                trigger_dl = True

            if trigger_dl:
                self.recenter_and_publish_cluster(cluster_pts, msg.header)
                final_detections.append(det)
                
        det_msg.objects = final_detections
        self.detection_pub.publish(det_msg)

        # 5) Markers
        if bool(self.params["debug_visualization"]):
            markers = create_detection_markers(final_detections, msg.header)
            self.detection_markers_pub.publish(markers)

        # 6) Republish original point cloud
        self.point_cloud_pub.publish(msg)

        self.get_logger().info(f"Detected {len(detections)} objects in {time.time() - overall_start:.3f}s")


def main(args=None):
    rclpy.init(args=args)
    node = MLDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
