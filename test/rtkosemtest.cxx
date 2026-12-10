#include <itkImageRegionConstIterator.h>
#include <itkImageRegionIteratorWithIndex.h>

#include "itkAddImageFilter.h"
#include "itkMaskImageFilter.h"
#include "itkTestingMacros.h"
#include "rtkConstantImageSource.h"
#include "rtkDrawEllipsoidImageFilter.h"
#include "rtkRayEllipsoidIntersectionImageFilter.h"
#include "rtkTest.h"

#ifdef USE_CUDA
#  include "itkCudaImage.h"
#endif
#include "rtkOSEMConeBeamReconstructionFilter.h"

/**
 * \file rtkosemtest.cxx
 *
 * \brief Functional test for OSEM reconstruction
 *
 * This test generates the projections of an ellipsoid and reconstructs the CT
 * image using the OSEM algorithm with different backprojectors (Voxel-Based,
 * Joseph and CUDA Voxel-Based). The generated results are compared to the
 * expected results (analytical calculation). The additive projections are
 * tested with projections to which a different value is added in each view.
 *
 * \author Antoine Robert
 */

int
rtkosemtest(int, char *[])
{
  constexpr unsigned int Dimension = 3;
  using OutputPixelType = float;

#ifdef USE_CUDA
  using OutputImageType = itk::CudaImage<OutputPixelType, Dimension>;
#else
  using OutputImageType = itk::Image<OutputPixelType, Dimension>;
#endif

#if FAST_TESTS_NO_CHECKS
  constexpr unsigned int NumberOfProjectionImages = 3;
#else
  constexpr unsigned int NumberOfProjectionImages = 60;
#endif

  // Constant image sources
  using ConstantImageSourceType = rtk::ConstantImageSource<OutputImageType>;
  constexpr double att = 0.0154;

  auto tomographySource = ConstantImageSourceType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(tomographySource, ConstantImageSource, ImageSource);

  auto volumeSource = ConstantImageSourceType::New();
  auto attenuationInput = ConstantImageSourceType::New();
  auto origin = itk::MakePoint(-67., -67., -67.);
#if FAST_TESTS_NO_CHECKS
  auto size = itk::MakeSize(2, 2, 2);
  auto spacing = itk::MakeVector(252., 252., 252.);
#else
  auto size = itk::MakeSize(24, 24, 24);
  auto spacing = itk::MakeVector(6., 6., 6.);
#endif
  tomographySource->SetOrigin(origin);
  tomographySource->SetSpacing(spacing);
  tomographySource->SetSize(size);
  tomographySource->SetConstant(0.);
  volumeSource->SetOrigin(origin);
  volumeSource->SetSpacing(spacing);
  volumeSource->SetSize(size);
  volumeSource->SetConstant(1.);
  attenuationInput->SetOrigin(origin);
  attenuationInput->SetSpacing(spacing);
  attenuationInput->SetSize(size);
  attenuationInput->SetConstant(att);

  auto projectionsSource = ConstantImageSourceType::New();
  origin = itk::MakePoint(-135., -135., -135.);
#if FAST_TESTS_NO_CHECKS
  size = itk::MakeSize(2, 2, NumberOfProjectionImages);
  spacing = itk::MakeVector(504., 504., 504.);
#else
  size = itk::MakeSize(24, 24, NumberOfProjectionImages);
  spacing = itk::MakeVector(12., 12., 8.);
#endif
  projectionsSource->SetOrigin(origin);
  projectionsSource->SetSpacing(spacing);
  projectionsSource->SetSize(size);
  projectionsSource->SetConstant(0.);

  // Geometry object
  auto geometry = rtk::ThreeDCircularProjectionGeometry::New();
  for (unsigned int noProj = 0; noProj < NumberOfProjectionImages; noProj++)
    geometry->AddProjection(600., 1200., noProj * 360. / NumberOfProjectionImages);

  // Create ellipsoid PROJECTIONS
  using REIType = rtk::RayEllipsoidIntersectionImageFilter<OutputImageType, OutputImageType>;
  REIType::Pointer rei;

  auto semiprincipalaxis = itk::MakeVector(60., 60., 60.);
  auto center = itk::MakePoint(0., 0., 0.);
  rei = REIType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(rei, RayEllipsoidIntersectionImageFilter, RayConvexIntersectionImageFilter);

  rei->SetAngle(0.);
  rei->SetDensity(1.);
  rei->SetCenter(center);
  rei->SetAxis(semiprincipalaxis);

  rei->SetInput(projectionsSource->GetOutput());
  rei->SetGeometry(geometry);

  // Update
  TRY_AND_EXIT_ON_ITK_EXCEPTION(rei->Update());

  // Create REFERENCE object (3D ellipsoid).
  using DEType = rtk::DrawEllipsoidImageFilter<OutputImageType, OutputImageType>;
  auto dsl = DEType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(dsl, DrawEllipsoidImageFilter, DrawConvexImageFilter);

  dsl->SetInput(tomographySource->GetOutput());
  dsl->SetAxis(semiprincipalaxis);
  ITK_TEST_SET_GET_VALUE(semiprincipalaxis, dsl->GetAxis());
  dsl->SetCenter(center);
  ITK_TEST_SET_GET_VALUE(center, dsl->GetCenter());
  constexpr DEType::ScalarType density = 1.;
  dsl->SetDensity(density);
  ITK_TEST_SET_GET_VALUE(density, dsl->GetDensity());
  constexpr DEType::ScalarType angle = 0.;
  dsl->SetAngle(angle);
  ITK_TEST_SET_GET_VALUE(angle, dsl->GetAngle());
  ITK_TEST_EXPECT_TRUE(dsl->GetPlaneDirections().empty());
  ITK_TEST_EXPECT_TRUE(dsl->GetPlanePositions().empty());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(dsl->Update());

  // Create attenuation map according to the reference object
  auto maskFilter = itk::MaskImageFilter<OutputImageType, OutputImageType>::New();
  maskFilter->SetInput(attenuationInput->GetOutput());
  maskFilter->SetMaskImage(dsl->GetOutput());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(maskFilter->Update());

  // OSEM reconstruction filtering
  using OSEMType = rtk::OSEMConeBeamReconstructionFilter<OutputImageType>;
  auto osem = OSEMType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(osem, OSEMConeBeamReconstructionFilter, IterativeConeBeamReconstructionFilter);

  osem->SetInput(0, volumeSource->GetOutput());
  osem->SetInput(1, rei->GetOutput());
  osem->SetGeometry(geometry);

  std::cout << "\n\n****** Case 1: Voxel-Based Backprojector, ML-EM 10 iterations ******" << std::endl;

  constexpr unsigned int numberOfIterations = 10;
  osem->SetNumberOfIterations(numberOfIterations);
  ITK_TEST_SET_GET_VALUE(numberOfIterations, osem->GetNumberOfIterations());
  osem->SetBackProjectionFilter(OSEMType::BP_VOXELBASED);
  osem->SetForwardProjectionFilter(OSEMType::FP_JOSEPH);
  osem->SetNumberOfProjectionsPerSubset(NumberOfProjectionImages);
  ITK_TEST_SET_GET_VALUE(NumberOfProjectionImages, osem->GetNumberOfProjectionsPerSubset());
  constexpr double betaRegularization = 0.;
  osem->SetBetaRegularization(betaRegularization);
  ITK_TEST_SET_GET_VALUE(betaRegularization, osem->GetBetaRegularization());
  constexpr bool storeNormalizationImages = true;
  osem->SetStoreNormalizationImages(storeNormalizationImages);
  ITK_TEST_SET_GET_VALUE(storeNormalizationImages, osem->GetStoreNormalizationImages());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(osem->Update());

  CheckImageQuality<OutputImageType>(osem->GetOutput(), dsl->GetOutput(), 0.047, 25.0, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

  std::cout
    << "\n\n****** Case 2: Joseph-Based Backprojector, OS-EM with 10 projections per subset and 4 iterations******"
    << std::endl;

  osem->SetNumberOfIterations(3);
  osem->SetBackProjectionFilter(OSEMType::BP_JOSEPH);
  osem->SetForwardProjectionFilter(OSEMType::FP_JOSEPH);
  osem->SetNumberOfProjectionsPerSubset(10);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(osem->Update());

  CheckImageQuality<OutputImageType>(osem->GetOutput(), dsl->GetOutput(), 0.032, 25.0, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

  std::cout
    << "\n\n****** Case 3: Voxel-Based Backprojector, OS-EM with 10 projections per subset and 3 iterations******"
    << std::endl;

  osem->SetNumberOfIterations(3);
  osem->SetBackProjectionFilter(OSEMType::BP_VOXELBASED);
  osem->SetForwardProjectionFilter(OSEMType::FP_JOSEPH);
  osem->SetNumberOfProjectionsPerSubset(10);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(osem->Update());

  CheckImageQuality<OutputImageType>(osem->GetOutput(), dsl->GetOutput(), 0.032, 25, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

#ifdef USE_CUDA
  std::cout << "\n\n****** Case 4: CUDA Voxel-Based Backprojector ******" << std::endl;

  osem->SetBackProjectionFilter(OSEMType::BP_CUDAVOXELBASED);
  osem->SetForwardProjectionFilter(OSEMType::FP_CUDARAYCAST);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(osem->Update());

  CheckImageQuality<OutputImageType>(osem->GetOutput(), dsl->GetOutput(), 0.032, 26, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;
#endif

  std::cout << "\n\n****** Case with additive projections: Joseph-Based Backprojector, OS-EM with 10 projections per "
               "subset and 3 iterations******"
            << std::endl;

  // Additive projections with a different value in each view (2, 11 or 20),
  // added to the projections and given as additive projections: the filter
  // must pair each projection with its own additive view
  auto additiveSource = ConstantImageSourceType::New();
  additiveSource->SetInformationFromImage(rei->GetOutput());
  additiveSource->SetConstant(0.);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(additiveSource->Update());
  OutputImageType::Pointer additive = additiveSource->GetOutput();
  additive->DisconnectPipeline();
  for (itk::ImageRegionIteratorWithIndex<OutputImageType> it(additive, additive->GetLargestPossibleRegion());
       !it.IsAtEnd();
       ++it)
    it.Set(2. + 9. * (it.GetIndex()[2] % 3));
  auto addFilter = itk::AddImageFilter<OutputImageType>::New();
  addFilter->SetInput1(rei->GetOutput());
  addFilter->SetInput2(additive);

  osem->SetInput(1, addFilter->GetOutput());
  osem->SetAdditiveProjections(additive);
  osem->SetBackProjectionFilter(OSEMType::BP_JOSEPH);
  osem->SetForwardProjectionFilter(OSEMType::FP_JOSEPH);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(osem->Update());

  CheckImageQuality<OutputImageType>(osem->GetOutput(), dsl->GetOutput(), 0.045, 25.0, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;
  osem->SetAdditiveProjections(nullptr);

  itk::ImageRegionIterator<OutputImageType> itRei(rei->GetOutput(), rei->GetOutput()->GetBufferedRegion());

  itRei.GoToBegin();

  while (!itRei.IsAtEnd())
  {
    typename OutputImageType::PixelType RefVal = itRei.Get();
    if (att == 0)
      itRei.Set(RefVal);
    else
      itRei.Set((1 - exp(-RefVal * att)) / (att));
    ++itRei;
  }
  osem->SetInput(1, rei->GetOutput());
  osem->SetInput(2, maskFilter->GetOutput());

  std::cout
    << "\n\n****** Case 5: Joseph Attenuated Backprojector, OS-EM with 10 projections per subset and 3 iterations******"
    << std::endl;

  osem->SetNumberOfIterations(3);
  osem->SetBackProjectionFilter(OSEMType::BP_JOSEPHATTENUATED);
  osem->SetForwardProjectionFilter(OSEMType::FP_JOSEPHATTENUATED);
  osem->SetNumberOfProjectionsPerSubset(10);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(osem->Update());

  CheckImageQuality<OutputImageType>(osem->GetOutput(), dsl->GetOutput(), 0.032, 25.0, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;
  return EXIT_SUCCESS;
}
