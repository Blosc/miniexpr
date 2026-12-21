cmake_minimum_required(VERSION 3.16.3)
project(miniexpr VERSION 1.0.0 LANGUAGES C)
if(NOT EMSCRIPTEN)
  find_package(Threads REQUIRED)
endif()
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(WIN32 AND NOT CMAKE_C_COMPILER_ID STREQUAL "Clang")
  message(FATAL_ERROR "Windows builds require clang-cl.")
endif()
if(WIN32
   AND DEFINED CMAKE_C_COMPILER_FRONTEND_VARIANT
   AND NOT CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  message(FATAL_ERROR "Windows builds require clang-cl (MSVC frontend variant).")
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(cmake/MiniexprOptions.cmake)

set(MINIEXPR_SOURCES
  src/core/ast_parser.c
  src/core/compile.c
  src/core/grid.c
  src/core/kernel.c
  src/core/strings.c
  src/reduce/pairwise_sum.c
  src/reduce/reduce.c
  src/simd/math_dispatch.c
  src/simd/sleef_dp.c
  src/simd/sleef_sp.c
  src/dsl/compare.c
  src/dsl/compile.c
  src/dsl/compile_support.c
  src/dsl/eval.c
  src/dsl/math_policy.c
  src/dsl/menudet_batch.c
  src/dsl/menudet_batch_complex.c
  src/dsl/menudet_cgen.c
  src/dsl/menudet_expr.c
  src/dsl/menudet_types.c
  src/dsl/menudet_validate.c
  src/dsl/parser.c
  src/simd_jit/avx2.c
  src/simd_jit/avx512.c
  src/simd_jit/common.c
  src/simd_jit/math_fuse.c
  src/simd_jit/neon.c
  src/jit/backend_cc.c
  src/jit/backend_libtcc.c
  src/jit/backend_wasm32.c
  src/jit/runtime_cache.c
  src/jit/runtime_host.c
)

if(MSVC)
  set_source_files_properties(src/dsl/menudet_batch.c src/reduce/pairwise_sum.c src/reduce/reduce.c PROPERTIES
    COMPILE_OPTIONS "/fp:precise")
else()
  set_source_files_properties(src/dsl/menudet_batch.c src/reduce/pairwise_sum.c src/reduce/reduce.c PROPERTIES
    COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
endif()

# Optimize cold compile-time/setup/emitter TUs for code size while keeping all
# hot runtime evaluation, SIMD, reduction, and fused-plan TUs at Release -O3.
set(MINIEXPR_COLD_SOURCES
  src/core/ast_parser.c
  src/core/compile.c
  src/dsl/compare.c
  src/dsl/compile.c
  src/dsl/compile_support.c
  src/dsl/math_policy.c
  src/dsl/menudet_cgen.c
  src/dsl/menudet_validate.c
  src/dsl/parser.c
  src/simd_jit/avx2.c
  src/simd_jit/avx512.c
  src/simd_jit/common.c
  src/simd_jit/neon.c
  src/jit/backend_cc.c
  src/jit/backend_libtcc.c
  src/jit/backend_wasm32.c
  src/jit/runtime_cache.c
  src/jit/runtime_host.c
)
if(MSVC)
  set_source_files_properties(${MINIEXPR_COLD_SOURCES} PROPERTIES
    COMPILE_OPTIONS "$<$<NOT:$<CONFIG:Debug>>:/Os>")
else()
  set_source_files_properties(${MINIEXPR_COLD_SOURCES} PROPERTIES
    COMPILE_OPTIONS "$<$<NOT:$<CONFIG:Debug>>:-Os>")
endif()

if(MINIEXPR_USE_SLEEF AND NOT EMSCRIPTEN)
  if(MSVC)
    set(_sleef_flags /fp:precise)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|X86_64|AMD64|amd64)$")
      list(APPEND _sleef_flags /arch:AVX2)
    endif()
  else()
    set(_sleef_flags -fno-fast-math -ffp-contract=off)
    if(APPLE AND CMAKE_OSX_ARCHITECTURES)
      # Cross and universal builds can target a different CPU from the host.
      if("x86_64" IN_LIST CMAKE_OSX_ARCHITECTURES)
        list(APPEND _sleef_flags -Xarch_x86_64 -mavx2 -Xarch_x86_64 -mfma)
      endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|X86_64|AMD64|amd64)$")
      list(APPEND _sleef_flags -mavx2 -mfma)
    endif()
  endif()
  set_source_files_properties(src/simd/sleef_dp.c src/simd/sleef_sp.c PROPERTIES
    COMPILE_OPTIONS "${_sleef_flags}")
  unset(_sleef_flags)
endif()

include(cmake/MiniexprFetchDeps.cmake)
include(cmake/MiniexprTinyccTargets.cmake)

function(miniexpr_setup_target target_name)
  if(NOT EMSCRIPTEN)
    target_link_libraries(${target_name} PRIVATE Threads::Threads)
  endif()
  target_sources(${target_name} PRIVATE ${MINIEXPR_SOURCES})
  target_include_directories(${target_name} PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
  target_compile_features(${target_name} PUBLIC c_std_99)
  if(NOT MSVC)
    target_compile_options(${target_name} PRIVATE
      -fvisibility=hidden
      -ffunction-sections
      -fdata-sections)
  endif()
  if(MINIEXPR_USE_SLEEF)
    target_compile_definitions(${target_name} PRIVATE ME_USE_SLEEF=1)
    target_include_directories(${target_name} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src/simd"
      "${sleef_SOURCE_DIR}"
      "${sleef_SOURCE_DIR}/src"
      "${sleef_SOURCE_DIR}/src/common"
      "${sleef_SOURCE_DIR}/src/arch"
    )
  else()
    target_compile_definitions(${target_name} PRIVATE ME_USE_SLEEF=0)
  endif()
  if(APPLE AND MINIEXPR_USE_ACCELERATE)
    target_compile_definitions(${target_name} PRIVATE ME_USE_ACCELERATE=1)
    target_link_libraries(${target_name} PRIVATE "-framework Accelerate")
  else()
    target_compile_definitions(${target_name} PRIVATE ME_USE_ACCELERATE=0)
  endif()
  if(MINIEXPR_ENABLE_TCC_JIT)
    target_compile_definitions(${target_name} PRIVATE ME_USE_LIBTCC_FALLBACK=1)
    if(DEFINED MINIEXPR_TINYCC_STAGED_SHARED_PATH)
      target_compile_definitions(${target_name}
        PRIVATE ME_DSL_JIT_LIBTCC_DEFAULT_PATH="${MINIEXPR_TINYCC_STAGED_SHARED_PATH}")
    endif()
  else()
    target_compile_definitions(${target_name} PRIVATE ME_USE_LIBTCC_FALLBACK=0)
  endif()
  if(MINIEXPR_DSL_TRACE_DEFAULT)
    target_compile_definitions(${target_name} PRIVATE ME_DSL_TRACE_DEFAULT=1)
  endif()
  if(MINIEXPR_USE_WASM32_JIT)
    target_compile_definitions(${target_name} PRIVATE ME_USE_WASM32_JIT=1)
    if(MINIEXPR_WASM32_SIDE_MODULE)
      target_compile_definitions(${target_name} PRIVATE ME_WASM32_SIDE_MODULE=1)
    else()
      target_compile_definitions(${target_name} PRIVATE ME_WASM32_SIDE_MODULE=0)
    endif()
    target_include_directories(${target_name} PRIVATE "${tinycc_SOURCE_DIR}")
    target_link_libraries(${target_name} PRIVATE miniexpr_wasm_libtcc)
  endif()
  if(WIN32 AND CMAKE_C_COMPILER_ID STREQUAL "Clang")
    # Builtin dispatch uses function addresses as operation identities. Release
    # ICF must not merge distinct callbacks (e.g. real/conj for Boolean inputs).
    target_link_options(${target_name} PUBLIC "/OPT:NOICF" "/OPT:REF")
    set(_miniexpr_builtins_names)
    if(CMAKE_VS_PLATFORM_NAME STREQUAL "ARM64"
       OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|AARCH64|arm64|aarch64)$")
      list(APPEND _miniexpr_builtins_names
        clang_rt.builtins-aarch64
        clang_rt.builtins-arm64)
    elseif(CMAKE_VS_PLATFORM_NAME STREQUAL "x64"
           OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|X86_64|amd64|x86_64)$")
      list(APPEND _miniexpr_builtins_names clang_rt.builtins-x86_64)
    endif()
    if(_miniexpr_builtins_names)
      unset(_miniexpr_builtins_lib CACHE)
      execute_process(
        COMMAND "${CMAKE_C_COMPILER}" -print-resource-dir
        OUTPUT_VARIABLE _miniexpr_clang_resource_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
      )
      if(_miniexpr_clang_resource_dir)
        foreach(_miniexpr_builtins_name IN LISTS _miniexpr_builtins_names)
          find_file(_miniexpr_builtins_lib
            NAMES "${_miniexpr_builtins_name}.lib"
            PATHS "${_miniexpr_clang_resource_dir}/lib/windows"
            NO_DEFAULT_PATH
          )
          if(_miniexpr_builtins_lib)
            break()
          endif()
        endforeach()
      endif()
      if(NOT _miniexpr_builtins_lib)
        find_library(_miniexpr_builtins_lib NAMES ${_miniexpr_builtins_names})
      endif()
      if(_miniexpr_builtins_lib)
        target_link_libraries(${target_name} PUBLIC "${_miniexpr_builtins_lib}")
      else()
        message(WARNING
          "MiniExpr: clang_rt builtins library not found for ${CMAKE_VS_PLATFORM_NAME}; using default toolchain runtime. Complex arithmetic may fail to link without the compiler runtime helpers.")
      endif()
      unset(_miniexpr_builtins_lib CACHE)
      unset(_miniexpr_builtins_name)
      unset(_miniexpr_clang_resource_dir)
    endif()
    unset(_miniexpr_builtins_names)
  endif()
  if(NOT WIN32)
    target_link_libraries(${target_name} PRIVATE m)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      target_link_libraries(${target_name} PRIVATE dl)
    endif()
  endif()
endfunction()

function(miniexpr_add_library_target target_name target_type)
  add_library(${target_name} ${target_type})
  miniexpr_setup_target(${target_name})
  if(TARGET miniexpr_tinycc)
    add_dependencies(${target_name} miniexpr_tinycc)
  endif()
endfunction()

if(MINIEXPR_BUILD_SHARED)
  miniexpr_add_library_target(miniexpr SHARED)
  if(WIN32)
    set_target_properties(miniexpr PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
  elseif(APPLE)
    target_link_options(miniexpr PRIVATE -Wl,-dead_strip)
  elseif(UNIX AND NOT EMSCRIPTEN)
    target_link_options(miniexpr PRIVATE -Wl,--gc-sections)
  endif()
endif()

if(MINIEXPR_BUILD_STATIC)
  miniexpr_add_library_target(miniexpr_static STATIC)
  set_target_properties(miniexpr_static PROPERTIES OUTPUT_NAME miniexpr)
  if(WIN32 AND MINIEXPR_BUILD_SHARED)
    # A DLL import library and static archive must not overwrite miniexpr.lib.
    set_target_properties(miniexpr_static PROPERTIES OUTPUT_NAME miniexpr_static)
  endif()
endif()

install(FILES
  "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
  "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE-TINYEXPR"
  "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE-SLEEF"
  "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE-LIBTCC"
  "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/miniexpr/licenses")

find_package(Threads)
if(Threads_FOUND)
  set(MINIEXPR_THREADS_LIB Threads::Threads)
endif()

if(MINIEXPR_BUILD_SHARED)
  set(MINIEXPR_DEFAULT_LIB miniexpr)
elseif(MINIEXPR_BUILD_STATIC)
  set(MINIEXPR_DEFAULT_LIB miniexpr_static)
endif()
if(MINIEXPR_DEFAULT_LIB)
  add_library(miniexpr::core ALIAS ${MINIEXPR_DEFAULT_LIB})
endif()

set(_miniexpr_install_core_default OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(_miniexpr_install_core_default ON)
endif()
# Embedding hosts opt in when their own installed targets depend on the core.
option(MINIEXPR_INSTALL_CORE "Install the core libraries, headers and CMake package" ${_miniexpr_install_core_default})
if(MINIEXPR_INSTALL_CORE)
  foreach(_miniexpr_install_target miniexpr miniexpr_static)
    if(TARGET ${_miniexpr_install_target})
      install(TARGETS ${_miniexpr_install_target}
        EXPORT miniexprTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    endif()
  endforeach()
  # Installed Emscripten static consumers need the same transitive target graph
  # as native consumers, including the optional wasm32 compiler archive.
  if(TARGET miniexpr_wasm_libtcc)
    install(TARGETS miniexpr_wasm_libtcc EXPORT miniexprTargets
      ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  endif()
  install(FILES src/miniexpr.h src/miniexpr_types.h src/miniexpr_kernel.h src/miniexpr_grid.h src/miniexpr_reduce.h
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
endif()

if(MINIEXPR_INSTALL_CORE AND MINIEXPR_DEFAULT_LIB)
  install(EXPORT miniexprTargets
    FILE miniexprTargets.cmake
    NAMESPACE miniexpr::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/miniexpr")
  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/miniexprConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/miniexprConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/miniexpr")
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/miniexprConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion)
  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/miniexprConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/miniexprConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/miniexpr")
endif()

if(MINIEXPR_BUILD_TESTS)
  enable_testing()
  # Resolve library sources and their per-file flags in this directory.
  if(TARGET miniexpr_static)
    set(MINIEXPR_WHITEBOX_LIB miniexpr_static)
  else()
    miniexpr_add_library_target(miniexpr_whitebox_static STATIC)
    set(MINIEXPR_WHITEBOX_LIB miniexpr_whitebox_static)
  endif()
  add_subdirectory(tests)
endif()

if(MINIEXPR_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(MINIEXPR_BUILD_BENCH)
  add_subdirectory(bench)
endif()
