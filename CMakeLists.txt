cmake_minimum_required(VERSION 3.17)   # 最低兼容版本（支持 ctest --no-tests=error）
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
        nearest_neighbor.core PROPERTIES LABELS "unit;core;L1;L2")
    set_tests_properties(
        nearest_neighbor.window PROPERTIES LABELS "unit;window;L1;L2")
    set_tests_properties(
        nearest_neighbor.one_to_one PROPERTIES LABELS "unit;one_to_one;L1;L2")

    add_executable(window_unique_multi_tests
        tests/test_window_unique_multi.cpp
    )
    target_link_libraries(window_unique_multi_tests PRIVATE robo_sync)
    add_test(NAME sync.window_unique_multi COMMAND window_unique_multi_tests)
    set_tests_properties(
        sync.window_unique_multi PROPERTIES LABELS "unit;window;one_to_one;multi_stream;L1;L2")

    add_executable(multi_stream_tests
        tests/test_multi_stream.cpp
    )
    target_link_libraries(multi_stream_tests PRIVATE robo_sync)
    add_test(NAME sync.multi_stream COMMAND multi_stream_tests)
    set_tests_properties(
        sync.multi_stream PROPERTIES LABELS "unit;multi_stream;L1;L2")

    add_executable(temporal_quality_tests tests/test_temporal_quality.cpp)
    target_link_libraries(temporal_quality_tests PRIVATE robo_sync)
    add_test(NAME qa.temporal_quality COMMAND temporal_quality_tests)
    set_tests_properties(qa.temporal_quality PROPERTIES LABELS "unit;qa;temporal_quality;L1;L2")

    add_executable(qa_online_reorder_tests tests/test_qa_online_reorder.cpp)
    target_link_libraries(qa_online_reorder_tests PRIVATE robo_sync)
    add_test(NAME qa.online_reorder COMMAND qa_online_reorder_tests)
    set_tests_properties(qa.online_reorder PROPERTIES LABELS "unit;qa;sliding_window;reorder;L1;L2")

    add_executable(clock_calibration_tests tests/test_clock_calibration.cpp)
    target_link_libraries(clock_calibration_tests PRIVATE robo_sync)
    add_test(NAME calib.clock_calibration COMMAND clock_calibration_tests)
    set_tests_properties(calib.clock_calibration PROPERTIES LABELS "unit;calib;clock_calibration;L1;L2")

    add_executable(resampler_tests tests/test_resampler.cpp)
    target_link_libraries(resampler_tests PRIVATE robo_sync)
    add_test(NAME calib.resampler COMMAND resampler_tests)
    set_tests_properties(calib.resampler PROPERTIES LABELS "unit;calib;resampler;L1;L2")

    # ==========================================
    # Phase 7: EuRoC MAV ASL & LeRobot v2.0/v2.1 适配器与评测工具
    # ==========================================
    add_executable(euroc_eval tools/euroc_eval.cpp)
    target_link_libraries(euroc_eval PRIVATE robo_sync)

    add_executable(euroc_loader_tests tests/test_euroc_loader.cpp)
    target_link_libraries(euroc_loader_tests PRIVATE robo_sync)
    add_test(
        NAME euroc.loader
        COMMAND euroc_loader_tests
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )
    set_tests_properties(euroc.loader PROPERTIES LABELS "unit;euroc;L1;L2")

    add_executable(lerobot_eval tools/lerobot_eval.cpp)
    target_link_libraries(lerobot_eval PRIVATE robo_sync)

    add_executable(lerobot_metrics_tests tests/test_lerobot_metrics.cpp)
    target_link_libraries(lerobot_metrics_tests PRIVATE robo_sync)
    add_test(
        NAME lerobot.metrics
        COMMAND lerobot_metrics_tests
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )
    set_tests_properties(lerobot.metrics PROPERTIES LABELS "unit;lerobot;L1;L2")

    # ==========================================
    # L3 / L4 全链路故障注入与端到端验证（T01-T11 + COMBO）
    # ==========================================
    add_executable(pipeline_harness tests/integration/pipeline_harness.cpp)
    target_link_libraries(pipeline_harness PRIVATE robo_sync)

    set(PIPELINE_SCENARIOS T01 T02 T03 T04 T05 T06 T07 T08 T09 T10 T11 COMBO)
    foreach(SCENARIO IN LISTS PIPELINE_SCENARIOS)
        add_test(
            NAME pipeline.L3.${SCENARIO}
            COMMAND pipeline_harness --scenario ${SCENARIO} --check
        )
        if(SCENARIO STREQUAL "T01")
            set_tests_properties(
                pipeline.L3.${SCENARIO} PROPERTIES LABELS "integration;L2;L3;${SCENARIO}")
        else()
            set_tests_properties(
                pipeline.L3.${SCENARIO} PROPERTIES LABELS "integration;L3;${SCENARIO}")
        endif()
    endforeach()

    option(ROBO_REQUIRE_PYTHON_TESTS "Require Python3 interpreter to register L4 E2E CTest" ON)
    if(ROBO_REQUIRE_PYTHON_TESTS)
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
    else()
        find_package(Python3 COMPONENTS Interpreter QUIET)
    endif()
    if(Python3_Interpreter_FOUND)
        add_test(
            NAME pipeline.L4.e2e
            COMMAND ${Python3_EXECUTABLE} -m unittest python/tests/test_pipeline_e2e.py -v
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        )
        set_tests_properties(
            pipeline.L4.e2e PROPERTIES
            LABELS "integration;L4;T01;T02;T03;T04;T05;T06;T07;T08;T09;T10;T11;COMBO"
            ENVIRONMENT "ROBO_PIPELINE_HARNESS=$<TARGET_FILE:pipeline_harness>;ROBO_REQUIRE_HARNESS=1"
        )

        add_test(
            NAME euroc.pipeline
            COMMAND ${Python3_EXECUTABLE} -m unittest python/tests/test_euroc_pipeline.py -v
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        )
        set_tests_properties(
            euroc.pipeline PROPERTIES
            LABELS "integration;euroc;L3"
            ENVIRONMENT "ROBO_EUROC_EVAL=$<TARGET_FILE:euroc_eval>;ROBO_REQUIRE_HARNESS=1"
        )

        add_test(
            NAME lerobot.pipeline
            COMMAND ${Python3_EXECUTABLE} -m unittest python/tests/test_lerobot_pipeline.py -v
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        )
        set_tests_properties(
            lerobot.pipeline PROPERTIES
            LABELS "integration;lerobot;L3"
            ENVIRONMENT "ROBO_LEROBOT_EVAL=$<TARGET_FILE:lerobot_eval>;ROBO_REQUIRE_HARNESS=1"
        )
    endif()
endif()
