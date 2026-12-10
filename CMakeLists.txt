cmake_minimum_required(VERSION 3.21)
project(stem_ode VERSION 1.1.0 LANGUAGES CXX)

option(STEM_ODE_NO_EXCEPTIONS_RTTI "Compile stem_ode without C++ exceptions and RTTI" OFF)
option(STEM_ODE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in stem_ode" ${PROJECT_IS_TOP_LEVEL})
option(STEM_ODE_BUILD_TESTS "Build stem_ode unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../keel" CACHE PATH "Local keel checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel" CACHE PATH "Local keel checkout")
    endif()
    if(STEM_ODE_NO_EXCEPTIONS_RTTI)
        set(KEEL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        2714eebb64c58fbcd5ca1da3249ca150557042a1
    )
    FetchContent_MakeAvailable(keel)
endif()

if(NOT TARGET keel::linalg)
    find_package(keel_linalg QUIET CONFIG)
    if(TARGET keel::keel_linalg AND NOT TARGET keel::linalg)
        add_library(keel::linalg ALIAS keel::keel_linalg)
    endif()
endif()
if(NOT TARGET keel::linalg)
    include(FetchContent)
    set(KEEL_LINALG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(STEM_ODE_NO_EXCEPTIONS_RTTI)
        set(KEEL_LINALG_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../linalg/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_LINALG)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_LINALG "${CMAKE_CURRENT_SOURCE_DIR}/../linalg" CACHE PATH "Local keel_linalg checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/linalg/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_LINALG)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_LINALG "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/linalg" CACHE PATH "Local keel_linalg checkout")
    endif()
    FetchContent_Declare(
        keel_linalg
        GIT_REPOSITORY https://github.com/keelcpp/linalg.git
        GIT_TAG        e43a2b6e949b793b1fb51ea3137d759abbcdb0fc
    )
    FetchContent_MakeAvailable(keel_linalg)
endif()

add_library(stem_ode STATIC
    src/ode.cpp
    src/ode15s.cpp
    src/ode_stiff.cpp
    src/ode113.cpp
    src/ode15i.cpp
    src/dde23.cpp
    src/bvp.cpp
)
add_library(stem::ode ALIAS stem_ode)

target_link_libraries(stem_ode
    PUBLIC keel::keel
    PRIVATE keel::linalg
)

target_compile_features(stem_ode PUBLIC cxx_std_20)
set_target_properties(stem_ode PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(stem_ode PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(MSVC)
    if(STEM_ODE_NO_EXCEPTIONS_RTTI)
        string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REGEX REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        target_compile_options(stem_ode PUBLIC /EHs-c- /GR-)
        target_compile_definitions(stem_ode PUBLIC _HAS_EXCEPTIONS=0)
    endif()
else()
    if(STEM_ODE_NO_EXCEPTIONS_RTTI)
        target_compile_options(stem_ode PUBLIC -fno-exceptions -fno-rtti)
    endif()
endif()

if(STEM_ODE_BUILD_TESTS)
    enable_testing()
endif()

keel_enforce_guidelines(stem_ode
    SCOPE ALL
    BAN_STL ON
    BAN_RAW_INTS ALL
    BAN_RAW_FLOATS ALL
    BAN_ARITHMETIC_STATIC_CAST ALL
    ALLOW_STDEXCEPT OFF
    ALLOWED_ANGLE_PREFIXES "keel/" "stem/"
    HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
    SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
    STANDALONE_HEADERS ${STEM_ODE_BUILD_TESTS}
    TEST_NAME test_guidelines_headers
    WARNINGS ON
    WARNINGS_AS_ERRORS ${STEM_ODE_WARNINGS_AS_ERRORS}
)

include(CMakePackageConfigHelpers)
install(TARGETS stem_ode EXPORT stem_odeTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/stem DESTINATION include)
install(EXPORT stem_odeTargets
    FILE stem_odeTargets.cmake
    NAMESPACE stem::
    DESTINATION lib/cmake/stem_ode
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/stem_odeConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_odeConfig.cmake"
    INSTALL_DESTINATION lib/cmake/stem_ode
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/stem_odeConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/stem_odeConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_odeConfigVersion.cmake"
    DESTINATION lib/cmake/stem_ode
)

if(STEM_ODE_BUILD_TESTS)
    enable_testing()

    add_executable(test_ode tests/test_ode.cpp)
    target_link_libraries(test_ode PRIVATE stem::ode)
    keel_enforce_guidelines(test_ode
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        BAN_ARITHMETIC_STATIC_CAST ALL
        ALLOW_STDEXCEPT OFF
        ALLOWED_ANGLE_PREFIXES "keel/" "stem/"
        WARNINGS ON
        WARNINGS_AS_ERRORS ${STEM_ODE_WARNINGS_AS_ERRORS}
    )
    add_test(NAME test_ode COMMAND test_ode)

    get_target_property(KEEL_CORE_INC_DIRS keel::keel INTERFACE_INCLUDE_DIRECTORIES)
    set(KEEL_CORE_INC_CLEAN "")
    foreach(IDIR IN LISTS KEEL_CORE_INC_DIRS)
        string(REGEX REPLACE "\\$<BUILD_INTERFACE:([^>]+)>" "\\1" IDIR_STRIPPED "${IDIR}")
        if(NOT IDIR_STRIPPED MATCHES "\\$<INSTALL_INTERFACE:" AND EXISTS "${IDIR_STRIPPED}")
            list(APPEND KEEL_CORE_INC_CLEAN "${IDIR_STRIPPED}")
        endif()
    endforeach()
    string(REPLACE ";" "|" KEEL_DEP_INC_JOINED "${KEEL_CORE_INC_CLEAN}")
    string(REPLACE ";" "|" KEEL_STD_INC_JOINED "${CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES}")

    add_test(
        NAME test_header_purity
        COMMAND ${CMAKE_COMMAND}
            "-DKEEL_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-DKEEL_DEP_INC_DIRS=${KEEL_DEP_INC_JOINED}"
            "-DCOMPILER_PATH=${CMAKE_CXX_COMPILER}"
            "-DCOMPILER_ID=${CMAKE_CXX_COMPILER_ID}"
            "-DSTD_INC_DIRS=${KEEL_STD_INC_JOINED}"
            "-DCMAKE_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckHeaderPurity.cmake"
    )
endif()
