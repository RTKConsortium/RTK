itk_wrap_module(RTK)

# Only load the ITK modules used by RTK's wrapping to speed up its import.
set(
  WRAPPER_LIBRARY_DEPENDS
  ITKCommon
  ITKImageFilterBase
  ITKImageFunction
  ITKFFT
  ITKIOImageBase
  ITKIOGDCM
  ITKIOMeta
  ITKBridgeNumPy
)
if(RTK_USE_CUDA)
  list(APPEND WRAPPER_LIBRARY_DEPENDS CudaCommon)
endif()

set(
  WRAPPER_SUBMODULE_ORDER
  itkFixedArrayRTK
  itkVectorRTK
  itkCovariantVectorRTK
  itkPointRTK
  itkContinuousIndexRTK
  itkMatrixRTK
  itkVariableLengthVectorRTK
  itkImageBaseRTK
  itkImageRTK
  itkCudaImageRTK
  itkVectorImageRTK
  itkImageDuplicatorRTK
  itkImageSourceRTK
  itkImageToImageFilterRTK
  itkInPlaceImageFilterRTK
  rtkFFTRampImageFilter
  rtkParkerShortScanImageFilter
  rtkScatterGlareCorrectionImageFilter
  rtkPolynomialGainCorrectionImageFilter
  rtkLagCorrectionImageFilter
  rtkTotalVariationDenoisingBPDQImageFilter
  itkCudaImageToImageFilterRTK
  itkCudaInPlaceImageFilterRTK
  rtkForwardProjectionImageFilter
  rtkZengBackProjectionImageFilter
  rtkZengForwardProjectionImageFilter
  itkPyBufferRTK
)

itk_auto_load_submodules()
itk_end_wrap_module()

configure_file(
  ${RTK_SOURCE_DIR}/wrapping/rtkConfig.py.in
  ${RTK_BINARY_DIR}/Wrapping/Generators/Python/rtkConfig.py
)

file(
  GLOB RTK_GROUP_SCRIPTS
  CONFIGURE_DEPENDS
  "${RTK_SOURCE_DIR}/applications/rtk*_group.py"
)
file(
  GLOB RTK_APP_SCRIPTS
  CONFIGURE_DEPENDS
  "${RTK_SOURCE_DIR}/applications/rtk*/rtk*.py"
)

wrap_itk_python_bindings_install(/itk "RTK"
  __init_rtk__.py
  ${RTK_GROUP_SCRIPTS}
  ${RTK_APP_SCRIPTS}
  ${RTK_BINARY_DIR}/Wrapping/Generators/Python/rtkConfig.py
  ${RTK_SOURCE_DIR}/wrapping/rtkExtras.py
  ${RTK_SOURCE_DIR}/applications/rtkargumentparser.py
)
