cmake_minimum_required(VERSION 3.28)
project(mashup_studio_dsp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Ensure optimization is active in ALL CMake profiles (including Debug) for both
# _dsp_stretch and nanobind-static, because unoptimized Signalsmith Stretch runs ~10x slower.
if(MSVC)
    foreach(flag_var IN ITEMS
        CMAKE_CXX_FLAGS
        CMAKE_CXX_FLAGS_DEBUG
        CMAKE_CXX_FLAGS_RELEASE
        CMAKE_CXX_FLAGS_RELWITHDEBINFO
        CMAKE_CXX_FLAGS_MINSIZEREL
    )
        if(DEFINED ${flag_var})
            string(REGEX REPLACE "/O[d012xs]" "" ${flag_var} "${${flag_var}}")
            string(REGEX REPLACE "/Ob[012]" "" ${flag_var} "${${flag_var}}")
            string(REGEX REPLACE "/RTC[1csu]+" "" ${flag_var} "${${flag_var}}")
        endif()
    endforeach()
    string(APPEND CMAKE_CXX_FLAGS " /O2")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    foreach(flag_var IN ITEMS
        CMAKE_CXX_FLAGS
        CMAKE_CXX_FLAGS_DEBUG
        CMAKE_CXX_FLAGS_RELEASE
        CMAKE_CXX_FLAGS_RELWITHDEBINFO
        CMAKE_CXX_FLAGS_MINSIZEREL
    )
        if(DEFINED ${flag_var})
            string(REGEX REPLACE "-O([0123sgz]|fast)" "" ${flag_var} "${${flag_var}}")
        endif()
    endforeach()
    string(APPEND CMAKE_CXX_FLAGS " -O3")
endif()

find_package(Python 3.13 REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE NB_DIR
    RESULT_VARIABLE NB_DIR_RESULT
)
if(NOT NB_DIR_RESULT EQUAL 0 OR NOT NB_DIR)
    message(FATAL_ERROR "Failed to locate nanobind CMake directory via `${Python_EXECUTABLE} -m nanobind --cmake_dir`.")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

# Vendored header-only MIT libraries (Licensing Track B; no network FetchContent)
add_library(signalsmith-linear INTERFACE)
target_include_directories(
    signalsmith-linear
    SYSTEM INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/signalsmith-linear/include"
)

add_library(signalsmith-stretch INTERFACE)
target_include_directories(
    signalsmith-stretch
    SYSTEM INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/signalsmith-stretch/include"
)
target_link_libraries(signalsmith-stretch INTERFACE signalsmith-linear)

find_package(Threads REQUIRED)

# PortAudio (conda-forge provides portaudioConfig.cmake on linux-64; fallback handles win-64 variants)
find_package(portaudio CONFIG QUIET)
if(NOT TARGET portaudio)
    find_path(PORTAUDIO_INCLUDE_DIR NAMES portaudio.h REQUIRED)
    find_library(PORTAUDIO_LIBRARY NAMES portaudio portaudio_x64 portaudio_x86 REQUIRED)
    add_library(portaudio UNKNOWN IMPORTED)
    set_target_properties(
        portaudio
        PROPERTIES
            IMPORTED_LOCATION "${PORTAUDIO_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${PORTAUDIO_INCLUDE_DIR}"
    )
endif()

nanobind_add_module(
    _dsp_stretch
    NOMINSIZE
    src/mashup_studio/_dsp_stretch.cpp
)

target_compile_features(_dsp_stretch PRIVATE cxx_std_17)
target_link_libraries(_dsp_stretch PRIVATE signalsmith-stretch)
target_compile_definitions(_dsp_stretch PRIVATE _USE_MATH_DEFINES NOMINMAX)

nanobind_add_module(
    _rt_audio
    NOMINSIZE
    src/mashup_studio/_rt_audio.cpp
)

target_compile_features(_rt_audio PRIVATE cxx_std_17)
target_link_libraries(_rt_audio PRIVATE portaudio Threads::Threads)
if(UNIX AND NOT APPLE)
    target_link_libraries(_rt_audio PRIVATE ${CMAKE_DL_LIBS})
endif()
target_compile_definitions(_rt_audio PRIVATE _USE_MATH_DEFINES NOMINMAX)

if(APPLE)
    set_target_properties(
        _rt_audio
        PROPERTIES
            BUILD_WITH_INSTALL_RPATH FALSE
            INSTALL_RPATH "@loader_path;@loader_path/../lib;@loader_path/../../../lib"
            INSTALL_RPATH_USE_LINK_PATH TRUE
    )
elseif(UNIX)
    set_target_properties(
        _rt_audio
        PROPERTIES
            BUILD_WITH_INSTALL_RPATH FALSE
            INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib;$ORIGIN/../../../lib"
            INSTALL_RPATH_USE_LINK_PATH TRUE
    )
endif()

if(MSVC)
    target_compile_options(_dsp_stretch PRIVATE /O2 /bigobj /W3)
    target_compile_definitions(
        _dsp_stretch
        PRIVATE
            MASHUP_STRETCH_OPT_FLAG="/O2"
            MASHUP_STRETCH_MSVC_OPTIMIZED=1
    )
    target_compile_options(_rt_audio PRIVATE /O2 /bigobj /W3)
    target_compile_definitions(
        _rt_audio
        PRIVATE
            MASHUP_RT_AUDIO_OPT_FLAG="/O2"
            MASHUP_RT_AUDIO_MSVC_OPTIMIZED=1
    )
else()
    # Explicitly force -O3 in ALL build profiles (Debug, Release, RelWithDebInfo, MinSizeRel, empty)
    target_compile_options(_dsp_stretch PRIVATE -O3 -Wall -Wextra)
    target_compile_definitions(_dsp_stretch PRIVATE MASHUP_STRETCH_OPT_FLAG="-O3")
    target_compile_options(_rt_audio PRIVATE -O3 -Wall -Wextra)
    target_compile_definitions(_rt_audio PRIVATE MASHUP_RT_AUDIO_OPT_FLAG="-O3")
endif()

install(TARGETS _dsp_stretch _rt_audio DESTINATION mashup_studio)
