#ifndef POINT_XYZIR_H_
#define POINT_XYZIR_H_

#include <pcl/point_types.h>
#include <pcl/impl/point_types.hpp>

/**
 * @brief A PCL point type that includes ring (uint16_t) and intensity (float).
 */
struct PointXYZIR
{
  PCL_ADD_POINT4D;    // quad-word XYZ
  float intensity;    // reflectivity or intensity
  uint16_t ring;      // laser ring index
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
} EIGEN_ALIGN16;

POINT_CLOUD_REGISTER_POINT_STRUCT(PointXYZIR,
    (float, x, x)
    (float, y, y)
    (float, z, z)
    (float, intensity, intensity)
    (uint16_t, ring, ring)
)

#endif  // POINT_XYZIR_H_

