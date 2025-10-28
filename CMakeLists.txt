cmake_minimum_required(VERSION 3.16)
project(HybridFireModelViewer LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTING "Enable testing" OFF)

find_package(SDL2 REQUIRED)
find_package(OpenGL REQUIRED)

include(FetchContent)

set(CMAKE_POLICY_VERSION 3.16)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

FetchContent_Declare(
    bullet3
    GIT_REPOSITORY https://github.com/bulletphysics/bullet3.git
    GIT_TAG 3.25
)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_BULLET2_DEMOS OFF CACHE BOOL "" FORCE)
set(BUILD_UNIT_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_CPU_DEMOS OFF CACHE BOOL "" FORCE)
set(BUILD_OPENGL3_DEMOS OFF CACHE BOOL "" FORCE)
set(BUILD_EXTRAS OFF CACHE BOOL "" FORCE)
set(BUILD_BULLET3 OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(bullet3)

add_library(lodepng STATIC external/lodepng.cpp)
target_include_directories(lodepng PUBLIC ${CMAKE_SOURCE_DIR}/external)

add_library(miniz STATIC external/miniz.c)
target_include_directories(miniz PUBLIC ${CMAKE_SOURCE_DIR}/external)

add_library(tinyexr INTERFACE)
target_include_directories(tinyexr INTERFACE ${CMAKE_SOURCE_DIR}/external)
target_link_libraries(tinyexr INTERFACE miniz)

add_executable(hybrid_fire_viewer
    src/main.cpp
    src/physics.cpp
)

target_link_libraries(hybrid_fire_viewer
    PRIVATE
        SDL2::SDL2
        OpenGL::GL
        lodepng
        tinyexr
        BulletDynamics
        BulletCollision
        LinearMath
)
target_include_directories(hybrid_fire_viewer PRIVATE
    ${bullet3_SOURCE_DIR}/src
    ${bullet3_BINARY_DIR}/src
)

target_compile_definitions(hybrid_fire_viewer PRIVATE GL_SILENCE_DEPRECATION)
target_compile_definitions(hybrid_fire_viewer PRIVATE DATASET_ROOT_PATH="${CMAKE_SOURCE_DIR}/dataset")

if (BUILD_TESTING)
    enable_testing()

    add_executable(physics_drift_test
        tests/physics_drift_test.cpp
        src/physics.cpp
    )
    target_include_directories(physics_drift_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_include_directories(physics_drift_test PRIVATE
        ${bullet3_SOURCE_DIR}/src
        ${bullet3_BINARY_DIR}/src
    )
    target_link_libraries(physics_drift_test PRIVATE
        BulletDynamics
        BulletCollision
        LinearMath
    )

    add_test(NAME physics_drift COMMAND physics_drift_test)
endif()
