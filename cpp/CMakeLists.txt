cmake_minimum_required(VERSION 3.16)
project(safeshield_core VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/O2 /W4)
else()
    add_compile_options(-O3 -Wall -Wextra -march=native)
endif()

option(BUILD_PYTHON_BINDINGS "Build PyBind11 Python extension (safeshield_cpp)" OFF)
option(BUILD_ROS2_NODE "Build ROS2 Humble/Jazzy safety shield node" OFF)
option(BUILD_TESTS "Build C++ unit & latency tests" ON)

add_library(safeshield_core STATIC
    src/qp_solver.cpp
    src/robust_cbf_shield.cpp
)
target_include_directories(safeshield_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
set_target_properties(safeshield_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTS)
    add_executable(test_cbf_core tests/test_cbf_core.cpp)
    target_link_libraries(test_cbf_core PRIVATE safeshield_core)
endif()

if(BUILD_PYTHON_BINDINGS)
    find_package(pybind11 REQUIRED)
    pybind11_add_module(safeshield_cpp src/pybind_module.cpp)
    target_link_libraries(safeshield_cpp PRIVATE safeshield_core)
endif()

if(BUILD_ROS2_NODE)
    find_package(ament_cmake REQUIRED)
    find_package(rclcpp REQUIRED)
    find_package(geometry_msgs REQUIRED)
    find_package(std_msgs REQUIRED)
    add_executable(safeshield_ros2_node ros2/safeshield_node.cpp)
    target_link_libraries(safeshield_ros2_node PRIVATE safeshield_core)
    ament_target_dependencies(safeshield_ros2_node rclcpp geometry_msgs std_msgs)
endif()
