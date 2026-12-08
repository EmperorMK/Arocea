cmake_minimum_required(VERSION 3.20)
project(ceraa_embed VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-linux-x64-1.32.0"
    CACHE PATH "Path to unpacked ONNX Runtime Linux x64 release")

if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
  message(FATAL_ERROR "ONNX Runtime headers not found at ${ONNXRUNTIME_ROOT}. Run scripts/fetch_deps.sh first.")
endif()

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/json.hpp")
  message(FATAL_ERROR "nlohmann/json.hpp not found at third_party/json.hpp. Run scripts/fetch_deps.sh first.")
endif()

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/ceraa_embed/unicode_tables.hpp")
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_unicode_tables.py"
    RESULT_VARIABLE GEN_RES
  )
  if(NOT GEN_RES EQUAL 0)
    message(FATAL_ERROR "Failed to generate unicode_tables.hpp")
  endif()
endif()

add_library(ceraa_embed_core STATIC
  src/tokenizer.cpp
  src/engine.cpp
  src/server.cpp
)

target_include_directories(ceraa_embed_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ONNXRUNTIME_ROOT}/include
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(ceraa_embed_core PRIVATE -Wall -Wextra -Wpedantic)

find_library(ONNXRUNTIME_LIB onnxruntime HINTS "${ONNXRUNTIME_ROOT}/lib" REQUIRED)
find_package(Threads REQUIRED)

target_link_libraries(ceraa_embed_core PUBLIC ${ONNXRUNTIME_LIB} Threads::Threads)

# Embed $ORIGIN/../lib and build-time ORT lib path into RPATH for standalone deployment
set(CMAKE_BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")
set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")

add_executable(ceraa-embedd src/main.cpp)
target_link_libraries(ceraa-embedd PRIVATE ceraa_embed_core)

add_executable(ceraa-eval src/cli_eval.cpp)
target_link_libraries(ceraa-eval PRIVATE ceraa_embed_core)
target_include_directories(ceraa-eval PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)

enable_testing()
add_executable(ceraa_unit_tests tests/test_engine.cpp)
target_link_libraries(ceraa_unit_tests PRIVATE ceraa_embed_core)
target_include_directories(ceraa_unit_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
add_test(NAME ceraa_unit_tests COMMAND ceraa_unit_tests
  "${CMAKE_CURRENT_SOURCE_DIR}/models/model_int8.onnx"
  "${CMAKE_CURRENT_SOURCE_DIR}/models/vocab.txt"
  "${CMAKE_CURRENT_SOURCE_DIR}/models/model_fp32.onnx"
)
