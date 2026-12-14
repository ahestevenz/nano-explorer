# Builds the pyorbslam fork's ORB-SLAM3 (and its DBoW2 / g2o / Sophus) without
# the Python binding, plus the offline runner. Used by the Dockerfile here.
cmake_minimum_required(VERSION 3.10)
project(orbslam3_offline C CXX)

set(PYORBSLAM_SRC "" CACHE PATH "pyorbslam's src/ directory")
if(NOT EXISTS "${PYORBSLAM_SRC}/ORB_SLAM3/CMakeLists.txt")
  message(FATAL_ERROR "Set PYORBSLAM_SRC to pyorbslam's src/ directory")
endif()

# Same flags as the robot's build (pyorbslam src/CMakeLists.txt): Debug, so
# NDEBUG stays undefined (a Release build "causes errors" there), plus -O3.
# -march=native is stripped from the third-party CMakeLists by the Dockerfile.
# Debug's -g is dropped: it doesn't change behaviour, and with it Optimizer.cc
# alone needs more memory than Docker Desktop's VM has to spare.
set(CMAKE_BUILD_TYPE Debug)
set(CMAKE_C_FLAGS_DEBUG "")
set(CMAKE_CXX_FLAGS_DEBUG "")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O3")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
set(CMAKE_CXX_STANDARD 14)
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)     # Sophus
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)  # Sophus

find_package(Eigen3 3.1.0 REQUIRED)

add_subdirectory(${PYORBSLAM_SRC}/DBoW2 DBoW2)
add_subdirectory(${PYORBSLAM_SRC}/g2o g2o)
add_subdirectory(${PYORBSLAM_SRC}/Sophus Sophus)
add_subdirectory(${PYORBSLAM_SRC}/ORB_SLAM3 ORB_SLAM3)

add_executable(orbslam3_offline orbslam3_offline.cc)
target_include_directories(orbslam3_offline PRIVATE ${EIGEN3_INCLUDE_DIR})
target_link_libraries(orbslam3_offline ORB_SLAM3 pthread)
