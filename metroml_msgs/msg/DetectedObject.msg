# fields for pose and dimensions
geometry_msgs/Pose pose
geometry_msgs/Vector3 scale
# field to keep confidence in the detected object class
float32 confidence_score
# field to keep length of the detected object.
float32 length
float32 score
# field to store the class label of the detected object
uint8 label
# field to store the meta information of the label of the detected object
uint8 meta_label

# Provenance and Metadata
uint8 source             # Origin of the detection (Rules or DL)
uint8 dl_trigger_reason  # Why was DL invoked?
string model_version     # Version of the DL model used

# Source Constants
uint8 SOURCE_RULES = 0
uint8 SOURCE_DEEP_LEARNING = 1
uint8 SOURCE_FUSED = 2

# DL Trigger Reason Constants
uint8 TRIGGER_NONE = 0
uint8 TRIGGER_LOW_CONFIDENCE = 1
uint8 TRIGGER_AMBIGUOUS_GEOMETRY = 2
uint8 TRIGGER_AGENT_REQUEST = 3

# constant value that the label can assume
uint8 CAR=0
uint8 CYCLIST=1
uint8 PEDESTRIAN=2
# constant value that the meta_label can assume when label = CAR
uint8 SMALL_CAR=0
uint8 LARGE_CAR=1
uint8 SMALL_TRUCK=2
uint8 SEMI_TRUCK=3
uint8 TRUCK=4
uint8 BUS=5
uint8 TRAIN=6

# constant value that the meta_label can assume when label = PEDESTRIAN
uint8 SMALL_PEDESTRIAN=0
uint8 LARGE_PEDESTRIAN=1
# constant value that the meta_label can assume when label = CYCLIST
uint8 BICYCLE=0
uint8 MOTORCYCLE=1