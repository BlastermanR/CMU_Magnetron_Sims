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

add_library(simulation_kernel_2D SHARED src/main.cpp src/setup.cpp)
target_compile_features(simulation_kernel_2D PRIVATE cxx_std_17)
target_include_directories(simulation_kernel_2D PRIVATE ${GMSH_INCLUDE_DIR})
target_link_libraries(simulation_kernel_2D PRIVATE Kokkos::kokkos ${GMSH_LIBRARY})
target_compile_definitions(simulation_kernel_2D PRIVATE SIMULATION_KERNEL_BUILD)
set_target_properties(simulation_kernel_2D PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)
