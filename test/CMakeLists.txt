# The test header file is generated in the same folder as RTKExport.h
if(ITK_SOURCE_DIR)
  set(_test_header_file "${ITKCommon_BINARY_DIR}/rtkTestConfiguration.h")
else()
  set(_test_header_file "${RTK_BINARY_DIR}/include/rtkTestConfiguration.h")
endif()
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/rtkTestConfiguration.h.in
  ${_test_header_file}
)

# Sets module info for tests, e.g., RTK_LIBRARIES and RTK-Test_LIBRARIES.
itk_module_test()

#-----------------------------------------------------------------------------
# Find ITK.
# Required to include ITK_USE_FILE in order to Register IO factories
# Force requested modules to be RTK and its dependencies only, otherwise all
# available factories will try to register themselves.
if(NOT ITK_DIR)
  set(ITK_DIR ${ITK_BINARY_DIR}/CMakeTmp)
endif()
find_package(
  ITK
  REQUIRED
  COMPONENTS
    RTK
    ${RTK_TEST_DEPENDS}
)
include(itkVersion)
if("${ITK_VERSION_MAJOR}" VERSION_LESS "6")
  include(${ITK_USE_FILE})
else()
  itk_generate_factory_registration()
endif()

# Prepare a test entry name from a test source path.
# - testfile: input source path
# - out_entry: output variable with "dir/name_without_ext"
function(rtk_prepare_test_entry testfile out_entry)
  get_filename_component(rtk_test_dir "${testfile}" DIRECTORY)
  get_filename_component(rtk_test_name_we "${testfile}" NAME_WE)
  if(rtk_test_dir STREQUAL "")
    set(rtk_test_entry "${rtk_test_name_we}")
  else()
    set(rtk_test_entry "${rtk_test_dir}/${rtk_test_name_we}")
  endif()

  # Detect example sources (they live under ../examples/) and prepare them
  # to be compiled into the test driver by renaming their `main` symbol.
  string(FIND "${testfile}" "../examples/" rtk_examples_prefix)
  if(rtk_examples_prefix EQUAL 0)
    string(MAKE_C_IDENTIFIER "${rtk_test_entry}" rtk_test_symbol)
    set_property(
      SOURCE
        ${testfile}
      APPEND
      PROPERTY
        COMPILE_DEFINITIONS
          "main=${rtk_test_symbol}"
    )
  endif()

  set(${out_entry} "${rtk_test_entry}" PARENT_SCOPE)
endfunction()

#-----------------------------------------------------------------------------
# rtk_add_test(testname testfile [DATA{}])
# Add regular test as opposed to tests depending on CUDA
set(RTKTests)
function(rtk_add_test testname testfile)
  # Collect unique test sources used to build the test driver.
  if(NOT "${testfile}" IN_LIST RTKTests)
    list(APPEND RTKTests "${testfile}")
    set(RTKTests "${RTKTests}" PARENT_SCOPE)
  endif()

  rtk_prepare_test_entry("${testfile}" rtk_test_entry)

  itk_add_test(NAME ${testname}
    COMMAND RTKTestDriver
    ${rtk_test_entry}
    ${ARGN}
  )
endfunction()

#-----------------------------------------------------------------------------
# rtk_add_cuda_test(testname testfile [DATA{}])
# Add test depending on CUDA
set(RTKCudaTests)
function(rtk_add_cuda_test testname testfile)
  if(RTK_USE_CUDA)
    if(NOT "${testfile}" IN_LIST RTKCudaTests)
      list(APPEND RTKCudaTests "${testfile}")
      set(RTKCudaTests "${RTKCudaTests}" PARENT_SCOPE)
    endif()

    rtk_prepare_test_entry("${testfile}" rtk_test_entry)

    itk_add_test(NAME ${testname}
      COMMAND RTKCudaTestDriver
      ${rtk_test_entry}
      ${ARGN}
    )
  endif()
endfunction()

# Use sha512 algorithm to generate content link
if(NOT ITK_SOURCE_DIR)
  set(ExternalData_LINK_CONTENT SHA512)
endif()

rtk_add_test(rtkFDKTest rtkfdktest.cxx)
rtk_add_cuda_test(rtkFDKCudaTest rtkfdktest.cxx)

rtk_add_cuda_test(rtkFDKProjWeightCompCudaTest rtkfdkprojweightcompcudatest.cxx)

rtk_add_test(rtkFBPParallelTest rtkfbpparalleltest.cxx)
rtk_add_cuda_test(rtkFBPParallelCudaTest rtkfbpparalleltest.cxx)

rtk_add_test(rtkImportTest rtkimporttest.cxx)
rtk_add_cuda_test(rtkImportCudaTest rtkimporttest.cxx)

rtk_add_cuda_test(rtkCropFilterCudaTest rtkcroptest.cxx)

rtk_add_test(rtkMotionCompensatedFDKTest rtkmotioncompensatedfdktest.cxx)
rtk_add_cuda_test(rtkMotionCompensatedFDKCudaTest rtkmotioncompensatedfdktest.cxx)

rtk_add_test(rtkDisplacedDetectorTest rtkdisplaceddetectortest.cxx)
rtk_add_cuda_test(rtkDisplacedDetectorCudaTest rtkdisplaceddetectortest.cxx)
rtk_add_cuda_test(rtkDisplacedDetectorCompCudaTest rtkdisplaceddetectorcompcudatest.cxx)

rtk_add_test(rtkDisplacedDetectorCompOffsetTest rtkdisplaceddetectorcompoffsettest.cxx)

rtk_add_test(rtkShortScanTest rtkshortscantest.cxx)
rtk_add_cuda_test(rtkShortScanCudaTest rtkshortscantest.cxx)
rtk_add_cuda_test(rtkShortScanCompCudaTest rtkshortscancompcudatest.cxx)

rtk_add_cuda_test(rtkRayBoxIntersectionCompCudaTest rtkrayboxintersectioncompcudatest.cxx)

rtk_add_test(rtkRampFilterTest rtkrampfiltertest.cxx)
rtk_add_cuda_test(rtkRampFilterCudaTest rtkrampfiltertest.cxx)

rtk_add_test(rtkRampFilterTest2 rtkrampfiltertest2.cxx)
rtk_add_cuda_test(rtkRampFilterCudaTest2 rtkrampfiltertest2.cxx)

rtk_add_test(rtkHilbertFilterTest rtkhilbertfiltertest.cxx)

rtk_add_test(rtkScatterGlareFilterTest rtkscatterglarefiltertest.cxx)
rtk_add_cuda_test(rtkScatterGlareFilterCudaTest rtkscatterglarefiltertest.cxx)

rtk_add_test(rtkScatterGlareFilterNoFFTWTest rtkscatterglarefiltertest.cxx)

rtk_add_test(rtkGainCorrectionTest rtkgaincorrectiontest.cxx)
rtk_add_cuda_test(rtkGainCorrectionCudaTest rtkgaincorrectiontest.cxx)

rtk_add_test(rtkForwardProjectionTest rtkforwardprojectiontest.cxx)
rtk_add_cuda_test(rtkForwardProjectionCudaTest rtkforwardprojectiontest.cxx)

rtk_add_test(rtkForwardProjectionClippingTest rtkforwardprojectionclippingtest.cxx)
rtk_add_cuda_test(rtkForwardProjectionClippingCudaTest rtkforwardprojectionclippingtest.cxx)

rtk_add_test(rtkBackProjectionClippingTest rtkbackprojectionclippingtest.cxx)
rtk_add_cuda_test(rtkBackProjectionClippingCudaTest rtkbackprojectionclippingtest.cxx)

rtk_add_test(rtkForwardAttenuatedProjectionTest rtkforwardattenuatedprojectiontest.cxx)
rtk_add_test(rtkZengProjectionTest rtkzengforwardprojectiontest.cxx)
rtk_add_cuda_test(rtkZengProjectionCudaTest rtkzengforwardprojectiontest.cxx)
rtk_add_cuda_test(rtkZengProjectionComparisonCudaTest rtkzengprojectioncomparisoncudatest.cxx)
rtk_add_test(rtkZengPSFTest rtkzengpsftest.cxx)
rtk_add_cuda_test(rtkZengPSFCudaTest rtkzengpsftest.cxx)
rtk_add_test(rtkZengVirtualDetectorTest rtkzengvirtualdetectortest.cxx)
rtk_add_cuda_test(rtkZengVirtualDetectorCudaTest rtkzengvirtualdetectortest.cxx)
rtk_add_test(rtkMaximumIntensityProjectionTest rtkmaximumintensityprojectiontest.cxx)

rtk_add_test(rtkGeometryFileTest rtkgeometryfiletest.cxx)

rtk_add_test(rtkFOVTest rtkfovtest.cxx)

rtk_add_test(rtkBinningTest rtkbinningtest.cxx)

rtk_add_test(rtkl0GradientNormTest rtkl0gradientnormtest.cxx)

rtk_add_test(rtkWaterPreCorrectionTest rtkwaterprecorrectiontest.cxx)

rtk_add_test(rtkLUTBasedVarI0RawToAttTest rtklutbasedvarI0rawtoatttest.cxx)

rtk_add_test(rtkDecomposeSpectralProjectionsTest rtkdecomposespectralprojectionstest.cxx
  DATA{Input/Spectral/no_vector_incident_spectrum.mha}
  DATA{Input/Spectral/detector_response.mha}
  DATA{Input/Spectral/material_attenuations.mha}
  DATA{Input/Spectral/incident_spectrum.mha}
)

rtk_add_test(rtkSpectralOneStepTest rtkspectralonesteptest.cxx
  DATA{Input/Spectral/OneStep/no_vector_incident_spectrum_64_rows.mha}
  DATA{Input/Spectral/detector_response.mha}
  DATA{Input/Spectral/material_attenuations.mha}
)
rtk_add_cuda_test(rtkSpectralOneStepCudaTest rtkspectralonesteptest.cxx
  DATA{Input/Spectral/OneStep/no_vector_incident_spectrum_64_rows.mha}
  DATA{Input/Spectral/detector_response.mha}
  DATA{Input/Spectral/material_attenuations.mha}
)

rtk_add_test(rtkProjectionsReaderVectorImageTest rtkprojectionsreadervectorimagetest.cxx
  DATA{Input/Spectral/OneStep/photonCounts.mha}
)

rtk_add_test(rtkVectorImageConvertersTest rtkvectorimageconverterstest.cxx)

rtk_add_test(rtkAmsterdamShroudTest rtkamsterdamshroudtest.cxx
  DATA{Baseline/AmsterdamShroud/Amsterdam_crop.mha}
  DATA{Baseline/AmsterdamShroud/Amsterdam.mha}
)

rtk_add_test(rtkVarianTest rtkvariantest.cxx
  DATA{Input/Varian/raw.hnd}
  DATA{Input/Varian/acqui.xml}
  DATA{Input/Varian/Proj_00000.xim}
  DATA{Input/Varian/acqui_probeam.xml}
  DATA{Input/Varian/image_00052.hnc}
  DATA{Baseline/Varian/geometry.xml}
  DATA{Baseline/Varian/attenuation.mha}
  DATA{Baseline/Varian/geometryProBeam.xml}
  DATA{Baseline/Varian/attenuationProBeam.mha}
  DATA{Baseline/Varian/geometryHnc.xml}
  DATA{Baseline/Varian/attenuationHnc.mha}
)

rtk_add_test(rtkElektaTest rtkelektatest.cxx
  DATA{Input/Elekta/IMAGE.DBF}
  DATA{Input/Elekta/FRAME.DBF}
  DATA{Input/Elekta/raw.his}
  DATA{Input/Elekta/_Frames.xml}
  DATA{Baseline/Elekta/geometry.xml}
  DATA{Baseline/Elekta/attenuation.mha}
  DATA{Baseline/Elekta/geometry5.xml}
)

rtk_add_test(rtkLUTTest rtkluttest.cxx
  DATA{Input/Elekta/raw.his}
  DATA{Baseline/Elekta/attenuation.mha}
)

rtk_add_test(rtkImagXTest rtkimagxtest.cxx
  DATA{Input/ImagX/1.dcm}
  DATA{Input/ImagX/calibration.xml}
  DATA{Input/ImagX/room.xml}
  DATA{Input/ImagX/raw.xml,raw.raw}
  DATA{Baseline/ImagX/geo.xml}
  DATA{Baseline/ImagX/attenuation.mha}
  DATA{Baseline/ImagX/attenuationDCM.mha}
)

rtk_add_test(rtkEdfTest rtkedftest.cxx
  DATA{Input/ESRF/raw.edf,dark.edf,refHST0000.edf}
  DATA{Baseline/ESRF/attenuation.mha}
)

rtk_add_test(rtkDigisensTest rtkdigisenstest.cxx
  DATA{Input/Digisens/calibration.cal}
  DATA{Input/Digisens/ima0010.tif}
  DATA{Baseline/Digisens/geometry.xml}
  DATA{Baseline/Digisens/attenuation.mha}
)

rtk_add_test(rtkXRadTest rtkxradtest.cxx
  DATA{Input/XRad/SolidWater_HiGain1x1.header}
  DATA{Input/XRad/SolidWater_HiGain1x1_firstProj.header,flat.header,flat.img,dark.header,dark.img,SolidWater_HiGain1x1_firstProj.img}
  DATA{Baseline/XRad/geometry.xml}
  DATA{Baseline/XRad/attenuation.mha}
)

rtk_add_test(rtkQuadricTest rtkquadrictest.cxx)

rtk_add_test(rtkProjectGeometricPhantomTest rtkprojectgeometricphantomtest.cxx
  DATA{Input/GeometricPhantom/SheppLogan_forbild.txt}
)

rtk_add_test(rtkDrawGeometricPhantomTest rtkdrawgeometricphantomtest.cxx
  DATA{Input/GeometricPhantom/SheppLogan_forbild.txt}
  DATA{Input/GeometricPhantom/Geometries_Forbild.txt}
)

rtk_add_test(rtkWeidingerForwardModelTest rtkweidingerforwardmodeltest.cxx
  DATA{Input/Spectral/OneStep/materialProjections.mha}
  DATA{Input/Spectral/OneStep/photonCounts.mha}
  DATA{Input/Spectral/OneStep/spectrum.mha}
  DATA{Input/Spectral/OneStep/projOfOnes.mha}
  DATA{Input/Spectral/OneStep/binnedDetectorResponse.csv}
  DATA{Input/Spectral/OneStep/materialAttenuations.csv}
  DATA{Baseline/Spectral/OneStep/out1.mha}
  DATA{Baseline/Spectral/OneStep/out2.mha}
)

rtk_add_test(rtkNewtonUpdateTest rtknewtonupdatetest.cxx
  DATA{Input/Spectral/OneStep/gradient.mha}
  DATA{Input/Spectral/OneStep/hessian.mha}
  DATA{Baseline/Spectral/OneStep/newtonUpdate.mha}
)

rtk_add_test(rtkSartTest rtksarttest.cxx)
rtk_add_cuda_test(rtkSartCudaTest rtksarttest.cxx)

rtk_add_test(rtkOsemTest rtkosemtest.cxx)
rtk_add_cuda_test(rtkOsemCudaTest rtkosemtest.cxx)

rtk_add_test(rtkFourDSartTest rtkfourdsarttest.cxx)
rtk_add_cuda_test(rtkFourDSartCudaTest rtkfourdsarttest.cxx)

rtk_add_test(rtkFourDConjugateGradientTest rtkfourdconjugategradienttest.cxx)
rtk_add_cuda_test(rtkFourDConjugateGradientCudaTest rtkfourdconjugategradienttest.cxx)

rtk_add_test(rtkCylindricalDetectorReconstructionTest rtkcylindricaldetectorreconstructiontest.cxx)
rtk_add_cuda_test(rtkCylindricalDetectorReconstructionCudaTest rtkcylindricaldetectorreconstructiontest.cxx)

rtk_add_test(rtkAdjointOperatorsTest rtkadjointoperatorstest.cxx)
rtk_add_cuda_test(rtkAdjointOperatorsCudaTest rtkadjointoperatorstest.cxx)

rtk_add_test(rtkFourDAdjointOperatorsTest rtkfourdadjointoperatorstest.cxx
  DATA{Input/Phases/phases_slow.txt}
)

rtk_add_test(rtkInterpolateSplatAdjointTest rtkinterpolatesplatadjointtest.cxx
  DATA{Input/Phases/phases_slow.txt}
)

rtk_add_test(rtkLaplacianTest rtklaplaciantest.cxx
  DATA{Baseline/Laplacian/Laplacian.mha}
)
rtk_add_cuda_test(rtkLaplacianCudaTest rtklaplaciantest.cxx
  DATA{Baseline/Laplacian/Laplacian.mha}
)

rtk_add_test(rtkTotalVariationTest rtktotalvariationtest.cxx)

rtk_add_test(rtkGradientTest rtkgradienttest.cxx)

rtk_add_test(rtkDivergenceTest rtkdivergencetest.cxx)

rtk_add_test(rtkLagCorrectionTest rtklagcorrectiontest.cxx)
rtk_add_cuda_test(rtkLagCorrectionCudaTest rtklagcorrectiontest.cxx)

rtk_add_test(rtkConjugateGradientTest rtkconjugategradienttest.cxx)

rtk_add_test(rtkWarpTest rtkwarptest.cxx)

rtk_add_test(rtkI0EstimationTest rtkI0estimationtest.cxx)

rtk_add_test(rtkSelectOneProjPerCycleTest rtkselectoneprojpercycletest.cxx)

# We cannot compile these tests using CPU if GPU is present
# This is because of rtkIterativeConeBeamReconstructionFilter
if(NOT RTK_USE_CUDA)
  rtk_add_test(rtkIterativeFDKTest rtkiterativefdktest.cxx)

  rtk_add_test(rtkConjugateGradientReconstructionTest rtkconjugategradientreconstructiontest.cxx)

  rtk_add_test(rtkFourDRoosterTest rtkfourdroostertest.cxx)

  rtk_add_test(rtkADMMWaveletsTest rtkadmmwaveletstest.cxx)

  rtk_add_test(rtkADMMTotalVariationTest rtkadmmtotalvariationtest.cxx
    DATA{Input/Phases/phases.txt}
    DATA{Input/Phases/phases_3projs.txt}
  )

  rtk_add_test(rtkRegularizedConjugateGradientTest rtkregularizedconjugategradienttest.cxx)

  rtk_add_test(rtkCyclicDeformationTest rtkcyclicdeformationtest.cxx)
endif()

rtk_add_cuda_test(rtkIterativeFDKCudaTest rtkiterativefdktest.cxx)
rtk_add_cuda_test(rtkConjugateGradientReconstructionCudaTest rtkconjugategradientreconstructiontest.cxx)
rtk_add_cuda_test(rtkFourDRoosterCudaTest rtkfourdroostertest.cxx)
rtk_add_cuda_test(rtkADMMWaveletsCudaTest rtkadmmwaveletstest.cxx)
rtk_add_cuda_test(rtkADMMTotalVariationCudaTest rtkadmmtotalvariationtest.cxx
  DATA{Input/Phases/phases.txt}
  DATA{Input/Phases/phases_3projs.txt}
)
rtk_add_cuda_test(rtkRegularizedConjugateGradientCudaTest rtkregularizedconjugategradienttest.cxx)
rtk_add_cuda_test(rtkCudaRaycastAdjointOperatorsCudaTest rtkcudaraycastadjointoperatorstest.cxx)
rtk_add_cuda_test(rtkCyclicDeformationCudaTest rtkcyclicdeformationtest.cxx)

rtk_add_test(rtkWaveletsTest rtkwaveletstest.cxx)

# Test the manager used to automatically clean up the gengetopt args_info structures
rtk_add_test(rtkArgsInfoManagerTest rtkargsinfomanagertest.cxx)

rtk_add_test(rtkGeometryCloneTest rtkgeometryclonetest.cxx)
rtk_add_test(rtkAngularGapsTest rtkangulargapstest.cxx)
rtk_add_test(rtkGeometryFromMatrixTest rtkgeometryfrommatrixtest.cxx)
rtk_add_test(rtkGeometryFromVectorsDetectorTest rtkgeometryfromvectorsdetectortest.cxx)
rtk_add_test(rtkParallelGeometryFromMatrixTest rtkparallelgeometryfrommatrixtest.cxx)

rtk_add_test(rtkOraTest rtkoratest.cxx
  DATA{Input/Ora/0_afterLog.ora.xml,0_afterLog.mhd,0_afterLog.raw}
  DATA{Baseline/Ora/geometry.xml}
  DATA{Input/Ora/2006137_20220918183246810.ora.xml,2006137_20220918183246810.mhd}
  DATA{Baseline/Ora/geometry_yawtilt.xml}
  DATA{Baseline/Ora/geometry_optitrack.xml}
  DATA{Baseline/Ora/attenuation.mha}
)

rtk_add_test(rtkBioscanTest rtkbioscantest.cxx
  DATA{Input/Bioscan/bioscan.dcm}
  DATA{Baseline/Bioscan/geometry.xml}
)

rtk_add_test(rtkVarianceReconstructionTest rtkvariancereconstructiontest.cxx)

# The example test sources live under ../examples/ and create_test_sourcelist
# derives the test driver function names from these relative paths. Those names
# are not valid C identifiers before CMake 3.25:
# See https://github.com/Kitware/CMake/commit/f0802b2f500447aca8cd0db3fc3ce802d7de8235.
if(CMAKE_VERSION VERSION_LESS 3.25)
  message(STATUS "RTK example tests require CMake 3.25 or newer, skipping them")
else()
  rtk_add_test(rtkFirstReconstructionExampleTest
    ../examples/FirstReconstruction/FirstReconstruction.cxx
    ${CMAKE_CURRENT_BINARY_DIR}/FirstReconstruction.mha
    ${CMAKE_CURRENT_BINARY_DIR}/FirstReconstruction.xml
  )
  rtk_add_cuda_test(rtkFirstCudaReconstructionExampleTest
    ../examples/FirstReconstruction/FirstCudaReconstruction.cxx
    ${CMAKE_CURRENT_BINARY_DIR}/FirstCudaReconstruction.mha
    ${CMAKE_CURRENT_BINARY_DIR}/FirstCudaReconstruction.xml
  )
  rtk_add_test(rtkInlineReconstructionExampleTest
    ../examples/InlineReconstruction/InlineReconstruction.cxx
  )
  rtk_add_test(rtkAddNoiseExampleTest
    ../examples/AddNoise/AddNoise.cxx
  )
  rtk_add_test(rtkGeometricPhantomExampleTest
    ../examples/GeometricPhantom/GeometricPhantom.cxx
    DATA{Input/Forbild/Thorax}
  )
  rtk_add_test(rtkConjugateGradientExampleTest
    ../examples/ConjugateGradient/ConjugateGradient.cxx
    DATA{Input/Forbild/Thorax}
  )
  rtk_add_test(rtkGenerateFourDDataExampleTest
    ../examples/GenerateFourDData/GenerateFourDData.cxx
  )
  set_tests_properties(
    rtkGenerateFourDDataExampleTest
    PROPERTIES
      FIXTURES_SETUP
        FourDData
  )
  rtk_add_test(rtkFourDConjugateGradientExampleTest
    ../examples/FourDConjugateGradient/FourDConjugateGradient.cxx
  )
  rtk_add_test(rtkFourDFDKExampleTest
    ../examples/FourDFDK/FourDFDK.cxx
  )
  rtk_add_test(rtkFourDROOSTERExampleTest
    ../examples/FourDROOSTER/FourDROOSTER.cxx
  )
  set_tests_properties(
    rtkFourDConjugateGradientExampleTest
    rtkFourDFDKExampleTest
    rtkFourDROOSTERExampleTest
    PROPERTIES
      FIXTURES_REQUIRED
        FourDData
  )
endif()

#-----------------------------------------------------------------------------
# Test drivers
createtestdriver(RTK "${RTK-Test_LIBRARIES}" "${RTKTests}")

if(RTK_USE_CUDA)
  createtestdriver(RTKCuda "${RTK-Test_LIBRARIES}" "${RTKCudaTests}")
  target_compile_definitions(RTKCudaTestDriver PRIVATE USE_CUDA)
endif()

# With ITK 6, the ImageIO meta-module carries the compile definition of the
# factory registration generated above.
if(NOT "${ITK_VERSION_MAJOR}" VERSION_LESS "6")
  target_link_libraries(RTKTestDriver PRIVATE ITK::ITKImageIO)
  if(RTK_USE_CUDA)
    target_link_libraries(RTKCudaTestDriver PRIVATE ITK::ITKImageIO)
  endif()
endif()
