cmake_minimum_required(VERSION 3.10)
project(metroml_msgs)

# Default to C++14
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 14)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(unique_identifier_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)

# Generate messages
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/TrackedObject.msg"
  "msg/TrackedObjectArrayStamped.msg"
  "msg/DetectedObject.msg"
  "msg/DetectedObjectArrayStamped.msg"
  "msg/Region.msg"
  "msg/RegionArray.msg"
  "msg/PredictedObject.msg"
  "msg/PredictedObjectArrayStamped.msg"
  "srv/NewRegion.srv"
  "srv/DeleteRegion.srv"
  DEPENDENCIES
    std_msgs
    sensor_msgs
    geometry_msgs
    unique_identifier_msgs
    builtin_interfaces
)

# Export dependencies for downstream packages
ament_export_dependencies(rosidl_default_runtime)

ament_package()
