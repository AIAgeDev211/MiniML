cmake_minimum_required(VERSION 3.16)
project(mini_ml_cpp)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(pcl_ros REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(metroml_msgs REQUIRED)
find_package(zone_manager REQUIRED)

find_package(PCL REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenMP)

include_directories(
  include
  ${PCL_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)
add_definitions(${PCL_DEFINITIONS})

# Executables
add_executable(mini_ml_cpp_node src/mini_ml_cpp_node.cpp)
ament_target_dependencies(mini_ml_cpp_node
  rclcpp
  rcl_interfaces
  builtin_interfaces
  sensor_msgs
  pcl_ros
  pcl_conversions
  visualization_msgs
  geometry_msgs
  metroml_msgs
  zone_manager
)
target_link_libraries(mini_ml_cpp_node ${PCL_LIBRARIES})

add_executable(mini_ml_zones_node src/mini_ml_zones_node.cpp)
ament_target_dependencies(mini_ml_zones_node
  rclcpp
  rcl_interfaces
  builtin_interfaces
  sensor_msgs
  pcl_ros
  pcl_conversions
  visualization_msgs
  geometry_msgs
  metroml_msgs
  zone_manager
)
target_link_libraries(mini_ml_zones_node ${PCL_LIBRARIES})

# Enable OpenMP only where needed
if(OpenMP_CXX_FOUND)
  message(STATUS "Found OpenMP: ${OpenMP_CXX_VERSION}")
  target_link_libraries(mini_ml_zones_node OpenMP::OpenMP_CXX)
endif()

# Install
install(TARGETS
  mini_ml_cpp_node
  mini_ml_zones_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config
  FILES_MATCHING PATTERN "*.yaml" PATTERN "*.yml"
)

# Install launch and rviz
install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
  FILES_MATCHING PATTERN "*.launch.py" PATTERN "*.xml"
)
install(DIRECTORY rviz/
  DESTINATION share/${PROJECT_NAME}/rviz
  FILES_MATCHING PATTERN "*.rviz"
)

# Tests
if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
