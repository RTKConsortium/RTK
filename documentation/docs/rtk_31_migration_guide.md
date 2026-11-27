# RTK v3.1 migration guide

This guide documents the changes which must be accounted for to migrate from
RTK 3.0 to RTK 3.1.

## IO factories are registered at program start

RTK used to call `rtk::RegisterIOFactories()` when a projection reader was
first updated. The function modified ITK's list of factories, which was not
thread safe if other threads created ITK objects at the same time, e.g., in the
[InlineReconstruction](../../examples/InlineReconstruction/README.md) example.

RTK no longer calls this function. RTK's IO factories (Varian, Elekta, ImagX,
ESRF, XRad, Ora, ...) are declared with `FACTORY_NAMES` in RTK's
`itk-module.cmake`, like ITK's own IO factories, and are registered at program
start by the code that CMake generates for your project. In your
`CMakeLists.txt`, request RTK as an ITK component and generate the
registration, as in the
[FirstReconstruction](../../examples/FirstReconstruction/README.md) example:

```cmake
find_package(ITK REQUIRED COMPONENTS RTK ITKImageIO)
if("${ITK_VERSION_MAJOR}" VERSION_LESS "6")
  include(${ITK_USE_FILE})
  set(MY_TARGETS ${ITK_LIBRARIES})
else()
  itk_generate_factory_registration()
  set(
    MY_TARGETS
    ${ITK_INTERFACE_LIBRARIES}
    ITK::ITKImageIO
    ITK::ITKFFTImageFilterInit
  )
endif()
target_link_libraries(MyApplication ${MY_TARGETS})
```

Without this registration, reading a projection file in one of RTK's formats
fails with `Cannot create ImageIOFactory`. Python is not affected because
`itk` registers the factories when RTK is imported.

`rtk::RegisterIOFactories()` and `rtkIOFactories.h` are deprecated. They are
removed when ITK is configured with `ITK_FUTURE_LEGACY_REMOVE=ON` and will be
removed in a future release. If you still call this function, call it in the
main thread before starting other threads.

`rtk::DCMImagXImageIOFactory` is now registered in front of the other
factories, so that ImagX DICOM files are read by `rtk::DCMImagXImageIO` and
not by `itk::GDCMImageIO`.
