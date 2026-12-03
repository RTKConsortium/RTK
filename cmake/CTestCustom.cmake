# Exclude files that are not part of the RTK library, applications and
# examples from coverage results, following ITK's CMake/CTestCustom.cmake.in.
# This file is only copied when RTK is built as an external module; when
# RTK is built within ITK, ITK's CTestCustom.cmake applies.
set(
  CTEST_CUSTOM_COVERAGE_EXCLUDE
  ${CTEST_CUSTOM_COVERAGE_EXCLUDE}
  # Exclude try_compile sources from coverage results:
  "/CMakeFiles/CMakeTmp/"
  # Exclude files from the test directories, including the generated test drivers
  ".*/test/.*"
  # Exclude ITK factory registration headers generated for the applications
  ".*/ITKFactoryRegistration/.*"
  # Exclude files from the third-party utilities directories
  ".*/utilities/.*"
  # Exclude FetchContent-downloaded dependencies, e.g. CudaCommon
  ".*/_deps/.*"
  # Exclude files from the wrapping directories
  ".*/wrapping/.*"
)
