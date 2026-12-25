cmake_minimum_required(VERSION 3.16)   # 最低兼容版本
project(robo_data_engine LANGUAGES CXX) # 项目名、语言

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(robo_sync STATIC
    src/nearest_neighbor.cpp
    src/window_and_unique_matcher.cpp
    src/multi_stream_matcher.cpp
    src/temporal_quality.cpp
    src/sliding_window_stats.cpp
)
target_include_directories(robo_sync PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(robo_sync PUBLIC cxx_std_17)

add_executable(main
    src/main.cpp
)
target_link_libraries(main PRIVATE robo_sync)

include(CTest)
if(BUILD_TESTING)
    add_executable(nearest_neighbor_tests
        tests/test_nearest_neighbor.cpp
    )
    target_link_libraries(nearest_neighbor_tests PRIVATE robo_sync)
    add_test(NAME nearest_neighbor.core COMMAND nearest_neighbor_tests core)
    add_test(NAME nearest_neighbor.window COMMAND nearest_neighbor_tests window)
    add_test(NAME nearest_neighbor.one_to_one COMMAND nearest_neighbor_tests one_to_one)
    set_tests_properties(
        nearest_neighbor.core PROPERTIES LABELS "unit;core")
    set_tests_properties(
        nearest_neighbor.window PROPERTIES LABELS "unit;window")
    set_tests_properties(
        nearest_neighbor.one_to_one PROPERTIES LABELS "unit;one_to_one")

    add_executable(window_unique_multi_tests
        tests/test_window_unique_multi.cpp
    )
    target_link_libraries(window_unique_multi_tests PRIVATE robo_sync)
    add_test(NAME sync.window_unique_multi COMMAND window_unique_multi_tests)
    set_tests_properties(
        sync.window_unique_multi PROPERTIES LABELS "unit;window;one_to_one;multi_stream")

    add_executable(multi_stream_tests
        tests/test_multi_stream.cpp
    )
    target_link_libraries(multi_stream_tests PRIVATE robo_sync)
    add_test(NAME sync.multi_stream COMMAND multi_stream_tests)
    set_tests_properties(
        sync.multi_stream PROPERTIES LABELS "unit;multi_stream")

    add_executable(temporal_quality_tests tests/test_temporal_quality.cpp)
    target_link_libraries(temporal_quality_tests PRIVATE robo_sync)
    add_test(NAME qa.temporal_quality COMMAND temporal_quality_tests)
    set_tests_properties(qa.temporal_quality PROPERTIES LABELS "unit;qa;temporal_quality")

    add_executable(qa_online_reorder_tests tests/test_qa_online_reorder.cpp)
    target_link_libraries(qa_online_reorder_tests PRIVATE robo_sync)
    add_test(NAME qa.online_reorder COMMAND qa_online_reorder_tests)
    set_tests_properties(qa.online_reorder PROPERTIES LABELS "unit;qa;sliding_window;reorder")

    add_executable(clock_calibration_tests tests/test_clock_calibration.cpp)
    target_link_libraries(clock_calibration_tests PRIVATE robo_sync)
    add_test(NAME calib.clock_calibration COMMAND clock_calibration_tests)
    set_tests_properties(calib.clock_calibration PROPERTIES LABELS "unit;calib;clock_calibration")

    add_executable(resampler_tests tests/test_resampler.cpp)
    target_link_libraries(resampler_tests PRIVATE robo_sync)
    add_test(NAME calib.resampler COMMAND resampler_tests)
    set_tests_properties(calib.resampler PROPERTIES LABELS "unit;calib;resampler")
endif()
