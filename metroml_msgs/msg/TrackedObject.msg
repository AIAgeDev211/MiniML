# unique ID from tracking system
unique_identifier_msgs/UUID id
string encoded_id
# information of the detected object
DetectedObject object
# linear and angular velocities of the detected object
geometry_msgs/Twist twist
# duration since the object was first tracked
builtin_interfaces/Duration time_of_life
# the state of the tracked object
uint8 state
# constant value that the state can assume
uint8 MOVING=0
uint8 STOP=1
uint8 STOP_GO=2
uint8 SLOW_ROLLING=3
uint8 STATIC=4
# tracked track [x1, y1, x2, y2, ..., xn, yn]
std_msgs/Float64MultiArray tracked_tracks