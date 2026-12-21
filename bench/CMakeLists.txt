file(GLOB MINIEXPR_BENCH_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.c")
foreach(bench_src IN LISTS MINIEXPR_BENCH_SOURCES)
  get_filename_component(bench_name "${bench_src}" NAME_WE)
  add_executable("${bench_name}" "${bench_src}")
  target_link_libraries("${bench_name}" PRIVATE ${MINIEXPR_DEFAULT_LIB} ${MINIEXPR_THREADS_LIB})
  if(NOT WIN32)
    target_link_libraries("${bench_name}" PRIVATE m)
  endif()
  if(EMSCRIPTEN)
    target_link_options("${bench_name}" PRIVATE
        "-sALLOW_TABLE_GROWTH=1"
        "-sALLOW_MEMORY_GROWTH=1"
        "-sINITIAL_MEMORY=134217728"
        "-sEXPORTED_RUNTIME_METHODS=addFunction,removeFunction")
  endif()
endforeach()
