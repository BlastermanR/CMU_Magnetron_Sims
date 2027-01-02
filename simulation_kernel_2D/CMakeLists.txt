cmake_minimum_required(VERSION 3.16)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

project(simulation_kernel_2D LANGUAGES CXX)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Kokkos CONFIG QUIET)
if(NOT Kokkos_FOUND)
    include(FetchContent)
    FetchContent_Declare(
        Kokkos
        URL https://github.com/kokkos/kokkos/archive/refs/tags/4.4.01.tar.gz
        URL_HASH SHA256=3f7096d17eaaa4004c7497ac082bf1ae3ff47b5104149e54af021a89414c3682
    )
    FetchContent_MakeAvailable(Kokkos)
endif()

find_path(GMSH_INCLUDE_DIR gmsh.h REQUIRED)
find_library(GMSH_LIBRARY NAMES gmsh REQUIRED)

find_program(CLANG_FORMAT_EXECUTABLE NAMES
    clang-format clang-format-20 clang-format-19 clang-format-18
    clang-format-17 clang-format-16 clang-format-15 clang-format-14
)
if(CLANG_FORMAT_EXECUTABLE)
    file(GLOB_RECURSE FORMAT_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*.h"
    )
    add_custom_target(format
        COMMAND "${CLANG_FORMAT_EXECUTABLE}" -i ${FORMAT_SOURCES}
        COMMENT "Formatting kernel sources"
        VERBATIM
    )
else()
    message(STATUS "clang-format not found; skipping source formatting")
endif()

add_library(simulation_kernel_2D SHARED
    src/main.cpp
    src/setup.cpp
    src/Drive.cpp
    src/gpu_code/deposition/deposit.cpp
    src/gpu_code/poisson/poisson.cpp
    src/gpu_code/advancement/push.cpp
    src/gpu_code/util/mesh_lookup.cpp
    src/gpu_code/advancement/events.cpp
    src/gpu_code/advancement/collisions.cpp
    src/gpu_code/advancement/surfaces.cpp
    src/gpu_code/advancement/commit.cpp
)
if(TARGET format)
    add_dependencies(simulation_kernel_2D format)
endif()
target_compile_features(simulation_kernel_2D PRIVATE cxx_std_17)
target_include_directories(simulation_kernel_2D PRIVATE src ${GMSH_INCLUDE_DIR})
target_link_libraries(simulation_kernel_2D PRIVATE Kokkos::kokkos ${GMSH_LIBRARY})
target_compile_definitions(simulation_kernel_2D PRIVATE SIMULATION_KERNEL_BUILD)
set_target_properties(simulation_kernel_2D PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_drive tests/test_drive.cpp src/Drive.cpp)
    target_compile_features(test_drive PRIVATE cxx_std_17)
    target_include_directories(test_drive PRIVATE src)
    add_test(NAME drive COMMAND test_drive)

    add_executable(test_deposit tests/test_deposit.cpp
        src/gpu_code/deposition/deposit.cpp src/gpu_code/util/mesh_lookup.cpp)
    target_compile_features(test_deposit PRIVATE cxx_std_17)
    target_include_directories(test_deposit PRIVATE src)
    target_link_libraries(test_deposit PRIVATE Kokkos::kokkos)
    add_test(NAME deposit COMMAND test_deposit)

    add_executable(test_poisson tests/test_poisson.cpp src/gpu_code/poisson/poisson.cpp)
    target_compile_features(test_poisson PRIVATE cxx_std_17)
    target_include_directories(test_poisson PRIVATE src)
    target_link_libraries(test_poisson PRIVATE Kokkos::kokkos)
    add_test(NAME poisson COMMAND test_poisson)

    add_executable(test_push tests/test_push.cpp
        src/gpu_code/advancement/push.cpp src/gpu_code/util/mesh_lookup.cpp
        src/gpu_code/deposition/deposit.cpp)
    target_compile_features(test_push PRIVATE cxx_std_17)
    target_include_directories(test_push PRIVATE src)
    target_link_libraries(test_push PRIVATE Kokkos::kokkos)
    add_test(NAME field_gather COMMAND test_push)

    add_executable(test_events tests/test_events.cpp
        src/gpu_code/advancement/events.cpp
        src/gpu_code/advancement/collisions.cpp
        src/gpu_code/advancement/surfaces.cpp
        src/gpu_code/advancement/push.cpp src/gpu_code/util/mesh_lookup.cpp)
    target_compile_features(test_events PRIVATE cxx_std_17)
    target_include_directories(test_events PRIVATE src)
    target_link_libraries(test_events PRIVATE Kokkos::kokkos)
    add_test(NAME particle_events COMMAND test_events)
endif()
