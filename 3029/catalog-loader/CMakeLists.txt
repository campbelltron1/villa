cmake_minimum_required(VERSION 3.22)
project(catalog_loader LANGUAGES C CXX)
enable_testing()

set(VC_READER_ENABLE_CUDA OFF)
set(VC_READER_BUILD_NATIVE_TESTS ON)
set(VC_READER_BUILD_PYTHON OFF)
set(VC_READER_BUILD_READER OFF)
add_subdirectory("${READER_DIR}" reader)

# The catalog tests alone do not compile store_metadata.cpp. Link only the
# functions the probe uses, so other reader backends need no stubs.
if(WITH_PROBE)
    add_executable(cache_probe cache_probe.cpp)
    set_target_properties(cache_probe PROPERTIES CXX_EXTENSIONS OFF)
    target_include_directories(cache_probe PRIVATE "${READER_DIR}")
    target_link_libraries(cache_probe PRIVATE vc_reader::catalog)
    if(APPLE)
        target_link_options(cache_probe PRIVATE LINKER:-dead_strip)
    else()
        target_compile_options(cache_probe PRIVATE -ffunction-sections -fdata-sections)
        target_link_options(cache_probe PRIVATE LINKER:--gc-sections)
    endif()
endif()
