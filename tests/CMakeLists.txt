add_executable(fmm_cuda_tests
    units/test_cuda_morton.cpp
    units/test_cuda_octree.cpp
    test_utils/morton_cpu_reference.cpp
    test_utils/octree_cpu_reference.cpp
)
target_include_directories(fmm_cuda_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/test_utils")
target_link_libraries(fmm_cuda_tests PRIVATE FMM::fmm GTest::gtest_main)
target_compile_features(fmm_cuda_tests PRIVATE cxx_std_17)

include(GoogleTest)
gtest_discover_tests(fmm_cuda_tests)
