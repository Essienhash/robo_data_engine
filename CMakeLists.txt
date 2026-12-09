cmake_minimum_required(VERSION 3.16)   # 最低兼容版本
project(demo LANGUAGES CXX)             # 项目名、语言

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(main
    src/main.cpp
    src/nearest_neighbor.cpp
    src/window_and_unique_matcher.cpp
)           # 生成可执行文件

target_include_directories(main PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

include(CTest)
if(BUILD_TESTING)
    add_executable(nearest_neighbor_tests
        tests/test_nearest_neighbor.cpp
        src/nearest_neighbor.cpp
        src/window_and_unique_matcher.cpp
    )
    target_include_directories(nearest_neighbor_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME nearest_neighbor_tests COMMAND nearest_neighbor_tests)
endif()
