cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA archs to compile for")
endif()

project(flashattn LANGUAGES CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(FA2_STAGE "10_fp16_tensor_cores" CACHE STRING "Cumulative fa2 implementation")
set(FA2_STAGES 00_baseline 01_register_residency 02_online_softmax 03_register_tiling 04_causal_tile_skipping 05_double_buffering 06_warp_all_reduce 07_base2_softmax 08_subwarp_tiling 09_fp16_staging 10_fp16_tensor_cores)
set_property(CACHE FA2_STAGE PROPERTY STRINGS ${FA2_STAGES})
if(NOT FA2_STAGE IN_LIST FA2_STAGES)
  message(FATAL_ERROR "Unknown FA2_STAGE '${FA2_STAGE}'; choose one of: ${FA2_STAGES}")
endif()
message(STATUS "fa2 stage: ${FA2_STAGE}")

set(FA2_SOURCE_STAGE ${FA2_STAGE})
if(FA2_STAGE STREQUAL "09_fp16_staging")
  set(FA2_SOURCE_STAGE 08_subwarp_tiling)
endif()

add_executable(flashattn
  src/main.cu
  src/naive_attention.cu
  src/flash_attention_v1.cu
  src/fa2/${FA2_SOURCE_STAGE}.cu
)

target_compile_definitions(flashattn PRIVATE FA2_STAGE="${FA2_STAGE}")
if(FA2_STAGE STREQUAL "09_fp16_staging" OR FA2_STAGE STREQUAL "10_fp16_tensor_cores")
  target_compile_definitions(flashattn PRIVATE FA2_FP16_INPUTS)
  set(PYTORCH_CHECK_ARGS --fp16-inputs)
endif()

if(FA2_STAGE STREQUAL "10_fp16_tensor_cores")
  target_compile_definitions(flashattn PRIVATE FA2_TENSOR_CORES)
  list(APPEND PYTORCH_CHECK_ARGS --fp16-weights)
endif()

target_compile_options(flashattn PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --ptxas-options=-v>
)

target_include_directories(flashattn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

find_package(CUDAToolkit REQUIRED)
target_link_libraries(flashattn PRIVATE CUDA::cudart)

find_package(Python3 COMPONENTS Interpreter REQUIRED)

add_custom_target(check
  COMMAND flashattn --check-only
  USES_TERMINAL VERBATIM
)

add_custom_target(run
  COMMAND flashattn
  USES_TERMINAL VERBATIM
)

add_custom_target(bench
  COMMAND flashattn --suite
  USES_TERMINAL VERBATIM
)

if(NOT DEFINED LABEL)
  set(LABEL "unlabeled" CACHE STRING "Label for benchmark rows in results/bench.csv")
endif()

add_custom_target(bench-locked
  COMMAND powershell -ExecutionPolicy Bypass -File
              ${CMAKE_CURRENT_SOURCE_DIR}/scripts/bench.ps1 ${LABEL}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  USES_TERMINAL VERBATIM
)

set(PROFILE_SECTIONS
  --section LaunchStats --section Occupancy --section SpeedOfLight
  --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Tables
  --section SchedulerStats --section WarpStateStats --section SourceCounters
  --section InstructionStats --section ComputeWorkloadAnalysis
)

add_custom_target(profile-fa1
  COMMAND ncu ${PROFILE_SECTIONS} --clock-control none --cache-control all --import-source on
              --launch-skip 20 --launch-count 1 -k flash_attention_v1_kernel
              -o flash_v1_report
              $<TARGET_FILE:flashattn> --no-check --variant flash_v1 --B 4 --H 8 --N 1024 --d 64 --warmup 20 --iters 1
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  USES_TERMINAL VERBATIM
)

add_custom_target(profile-fa2
  COMMAND ncu ${PROFILE_SECTIONS} --clock-control none --cache-control all --import-source on
              --launch-skip 30 --launch-count 1 -k flash_attention_v2_kernel
              -o flash_v2_report
              $<TARGET_FILE:flashattn> --no-check --variant flash_v2 --B 4 --H 8 --N 512 --d 64 --warmup 30 --iters 1
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  USES_TERMINAL VERBATIM
)

add_custom_target(trace-fa1
  COMMAND nsys profile -o flash_v1_trace --force-overwrite true
              $<TARGET_FILE:flashattn> --no-check --variant flash_v1 --N 1024 --iters 5
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  USES_TERMINAL VERBATIM
)

add_custom_target(trace-fa2
  COMMAND nsys profile -o flash_v2_trace --force-overwrite true
              $<TARGET_FILE:flashattn> --no-check --variant flash_v2 --N 1024 --iters 5
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  USES_TERMINAL VERBATIM
)

add_dependencies(check   flashattn)
add_dependencies(run     flashattn)
add_dependencies(bench   flashattn)
add_dependencies(bench-locked flashattn)
add_dependencies(profile-fa1 flashattn)
add_dependencies(profile-fa2 flashattn)
add_dependencies(trace-fa1   flashattn)
add_dependencies(trace-fa2   flashattn)

enable_testing()
add_test(NAME correctness COMMAND flashattn --check-only)
add_test(NAME benchmark_contract
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_benchmark.py)
add_test(NAME pytorch_correctness
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_pytorch.py ${PYTORCH_CHECK_ARGS}
                 --binary $<TARGET_FILE:flashattn>)
add_test(NAME library_contract
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_library.py
                 --binary $<TARGET_FILE:flashattn>)

find_program(COMPUTE_SANITIZER_EXECUTABLE compute-sanitizer
             HINTS "${CUDAToolkit_BIN_DIR}/../compute-sanitizer")
if(COMPUTE_SANITIZER_EXECUTABLE)
  add_test(NAME naive_softmax_racecheck
           COMMAND ${COMPUTE_SANITIZER_EXECUTABLE} --tool racecheck --error-exitcode 99
                   --target-processes application-only $<TARGET_FILE:flashattn>
                   --check-only --variant naive --B 1 --H 1 --N 1024 --d 128)
endif()
