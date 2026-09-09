cmake_minimum_required(VERSION 3.20)

project(sovereign_solver
    VERSION 0.1.0
    DESCRIPTION "Sovereign mathematical optimization solver"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Shared warning settings so future libraries (sovereign_io, sovereign_linalg,
# sovereign_lp, ...) can reuse the same convention without redesign.
function(sovereign_enable_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

set(SOURCES
    src/core/variable.cpp
    src/core/constraint.cpp
    src/core/objective.cpp
    src/core/model.cpp
    src/solution/solution.cpp
    src/io/mps_parser.cpp
    src/linalg/csr_matrix.cpp
    src/linalg/csc_matrix.cpp
    src/linalg/vector.cpp
    src/linalg/lu_factorization.cpp
    src/lp/basis.cpp
    src/lp/basis_solver.cpp
    src/lp/simplex_solver.cpp
    src/lp/presolve.cpp
)

add_library(sovereign_core STATIC ${SOURCES})

target_include_directories(sovereign_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)

sovereign_enable_warnings(sovereign_core)

add_executable(basic_lp examples/basic_lp.cpp)
target_link_libraries(basic_lp PRIVATE sovereign_core)
sovereign_enable_warnings(basic_lp)

add_executable(sovereign_parse examples/sovereign_parse.cpp)
target_link_libraries(sovereign_parse PRIVATE sovereign_core)
sovereign_enable_warnings(sovereign_parse)

add_executable(sovereign_presolve examples/sovereign_presolve.cpp)
target_link_libraries(sovereign_presolve PRIVATE sovereign_core)
sovereign_enable_warnings(sovereign_presolve)

enable_testing()
add_subdirectory(tests)
