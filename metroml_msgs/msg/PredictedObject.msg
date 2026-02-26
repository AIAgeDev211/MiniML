# unique ID from tracking system
unique_identifier_msgs/UUID id
string encoded_id
# information of the detected object
DetectedObject object
# predicts track [x1, y1, x2, y2, ..., xn, yn]
std_msgs/Float64MultiArray predicted_tracks