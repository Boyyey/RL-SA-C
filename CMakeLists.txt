cmake_minimum_required(VERSION 3.20)
project(rl_engine C)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

add_library(rl_engine STATIC
    core/math.c
    core/tensor.c
    env/env.c
    algo/algo.c
    nn/layer.c
    nn/optimizer.c
    physics/world.c
    render/ascii.c
    replay/replay_buffer.c
    multiagent/multiagent.c
)

target_include_directories(rl_engine
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

if(MSVC)
    target_compile_options(rl_engine PRIVATE /W4 /permissive-)
else()
    target_compile_options(rl_engine PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(rl
    cli/main.c
    cli/config_loader.c
)

target_link_libraries(rl
    PRIVATE
        rl_engine
)

if(MSVC)
    target_compile_options(rl PRIVATE /W4 /permissive-)
else()
    target_compile_options(rl PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(rl_tests
    tests/replay_tests.c
)

target_link_libraries(rl_tests
    PRIVATE
        rl_engine
)

if(MSVC)
    target_compile_options(rl_tests PRIVATE /W4 /permissive-)
else()
    target_compile_options(rl_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()
