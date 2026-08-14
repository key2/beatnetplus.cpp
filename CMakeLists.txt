cmake_minimum_required(VERSION 3.14)
project(beatnetplus.cpp CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ggml: use a local checkout when available (sibling directory by default),
# otherwise fetch it. Used for the GGUF weight container.
set(BEATNETPLUS_GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../ggml" CACHE PATH "path to ggml source tree")
if(TARGET ggml)
    # already provided by a parent project
elseif(EXISTS "${BEATNETPLUS_GGML_DIR}/CMakeLists.txt")
    add_subdirectory(${BEATNETPLUS_GGML_DIR} ${CMAKE_BINARY_DIR}/ggml)
else()
    include(FetchContent)
    FetchContent_Declare(ggml GIT_REPOSITORY https://github.com/ggml-org/ggml.git GIT_TAG master)
    FetchContent_MakeAvailable(ggml)
endif()

add_library(beatnetplus_core
    src/common.cpp
    src/compute.cpp
    src/audio.cpp
    src/features.cpp
    src/model.cpp
    src/particle_filter.cpp
    src/stream.cpp
)
target_include_directories(beatnetplus_core PUBLIC src third_party)
target_link_libraries(beatnetplus_core PUBLIC ggml)

if(APPLE)
    target_link_libraries(beatnetplus_core PUBLIC "-framework AudioToolbox" "-framework CoreFoundation")
endif()

add_executable(beatnetplus-cli src/main.cpp)
target_link_libraries(beatnetplus-cli PRIVATE beatnetplus_core)

add_executable(beatnetplus-test tests/test_parity.cpp)
target_link_libraries(beatnetplus-test PRIVATE beatnetplus_core)

add_executable(beatnetplus-debug-graph tests/debug_graph.cpp)
target_link_libraries(beatnetplus-debug-graph PRIVATE beatnetplus_core)
