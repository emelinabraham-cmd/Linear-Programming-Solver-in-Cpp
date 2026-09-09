include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(googletest)

add_executable(test_model core/test_model.cpp)
target_link_libraries(test_model PRIVATE sovereign_core GTest::gtest_main)
sovereign_enable_warnings(test_model)

add_executable(test_mps_parser io/test_mps_parser.cpp)
target_link_libraries(test_mps_parser PRIVATE sovereign_core GTest::gtest_main)
target_compile_definitions(test_mps_parser PRIVATE
    TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
sovereign_enable_warnings(test_mps_parser)

add_executable(test_csr_matrix linalg/test_csr_matrix.cpp)
target_link_libraries(test_csr_matrix PRIVATE sovereign_core GTest::gtest_main)
sovereign_enable_warnings(test_csr_matrix)

add_executable(test_csc_matrix linalg/test_csc_matrix.cpp)
target_link_libraries(test_csc_matrix PRIVATE sovereign_core GTest::gtest_main)
sovereign_enable_warnings(test_csc_matrix)

add_executable(test_vector linalg/test_vector.cpp)
target_link_libraries(test_vector PRIVATE sovereign_core GTest::gtest_main)
sovereign_enable_warnings(test_vector)

add_executable(test_lu_factorization linalg/test_lu_factorization.cpp)
target_link_libraries(test_lu_factorization PRIVATE sovereign_core GTest::gtest_main)
sovereign_enable_warnings(test_lu_factorization)

add_executable(test_basis lp/test_basis.cpp)
target_link_libraries(test_basis PRIVATE sovereign_core GTest::gtest_main)
sovereign_enable_warnings(test_basis)

add_executable(test_basis_solver lp/test_basis_solver.cpp)
target_link_libraries(test_basis_solver PRIVATE sovereign_core GTest::gtest_main)
sovereign_enable_warnings(test_basis_solver)

add_executable(test_simplex_solver lp/test_simplex_solver.cpp)
target_link_libraries(test_simplex_solver PRIVATE sovereign_core GTest::gtest_main)
target_compile_definitions(test_simplex_solver PRIVATE
    TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
sovereign_enable_warnings(test_simplex_solver)

add_executable(test_presolve lp/test_presolve.cpp)
target_link_libraries(test_presolve PRIVATE sovereign_core GTest::gtest_main)
target_compile_definitions(test_presolve PRIVATE
    TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
sovereign_enable_warnings(test_presolve)

add_executable(test_presolve_integration lp/test_presolve_integration.cpp)
target_link_libraries(test_presolve_integration PRIVATE sovereign_core GTest::gtest_main)
target_compile_definitions(test_presolve_integration PRIVATE
    TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
sovereign_enable_warnings(test_presolve_integration)

include(GoogleTest)
gtest_discover_tests(test_model)
gtest_discover_tests(test_mps_parser)
gtest_discover_tests(test_csr_matrix)
gtest_discover_tests(test_csc_matrix)
gtest_discover_tests(test_vector)
gtest_discover_tests(test_lu_factorization)
gtest_discover_tests(test_basis)
gtest_discover_tests(test_basis_solver)
gtest_discover_tests(test_simplex_solver)
gtest_discover_tests(test_presolve)
gtest_discover_tests(test_presolve_integration)
