#include <itkImageRegionConstIterator.h>
#include <itkTestingMacros.h>

#include "rtkConstantImageSource.h"
#include "rtkDrawEllipsoidImageFilter.h"
#include "rtkRayEllipsoidIntersectionImageFilter.h"
#include "rtkTest.h"

#ifdef USE_CUDA
#  include "itkCudaImage.h"
#endif
#include "rtkSARTConeBeamReconstructionFilter.h"

/**
 * \file rtksarttest.cxx
 *
 * \brief Functional test for SART reconstruction
 *
 * This test generates the projections of an ellipsoid and reconstructs the CT
 * image using the SART algorithm with different backprojectors (Voxel-Based,
 * Joseph and CUDA Voxel-Based). The generated results are compared to the
 * expected results (analytical calculation).
 *
 * \author Simon Rit and Marc Vila
 */

int
rtksarttest(int, char *[])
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
  constexpr unsigned int NumberOfProjectionImages = 120;
#endif

  // Constant image sources
  using ConstantImageSourceType = rtk::ConstantImageSource<OutputImageType>;
  auto tomographySource = ConstantImageSourceType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(tomographySource, ConstantImageSource, ImageSource);

  auto origin = itk::MakePoint(-127., -127., -127.);
#if FAST_TESTS_NO_CHECKS
  auto size = itk::MakeSize(2, 2, 2);
  auto spacing = itk::MakeVector(252., 252., 252.);
#else
  auto size = itk::MakeSize(64, 64, 64);
  auto spacing = itk::MakeVector(4., 4., 4.);
#endif
  tomographySource->SetOrigin(origin);
  tomographySource->SetSpacing(spacing);
  tomographySource->SetSize(size);
  tomographySource->SetConstant(0.);

  auto projectionsSource = ConstantImageSourceType::New();
  origin = itk::MakePoint(-255., -255., -255.);
#if FAST_TESTS_NO_CHECKS
  size = itk::MakeSize(2, 2, NumberOfProjectionImages);
  spacing = itk::MakeVector(504., 504., 504.);
#else
  size = itk::MakeSize(64, 64, NumberOfProjectionImages);
  spacing = itk::MakeVector(8., 8., 8.);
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

  rei = REIType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(rei, RayEllipsoidIntersectionImageFilter, RayConvexIntersectionImageFilter);

  rei->SetAngle(0.);
  rei->SetDensity(1.);
  rei->SetCenter({});
  rei->SetAxis(itk::MakeVector(90., 90., 90.));

  rei->SetInput(projectionsSource->GetOutput());
  rei->SetGeometry(geometry);

  // Update
  TRY_AND_EXIT_ON_ITK_EXCEPTION(rei->Update());

  // Create REFERENCE object (3D ellipsoid).
  auto dsl = rtk::DrawEllipsoidImageFilter<OutputImageType, OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(dsl, DrawEllipsoidImageFilter, DrawConvexImageFilter);

  dsl->SetInput(tomographySource->GetOutput());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(dsl->Update())

  // SART reconstruction filtering
  using SARTType = rtk::SARTConeBeamReconstructionFilter<OutputImageType>;
  auto sart = SARTType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(sart, SARTConeBeamReconstructionFilter, IterativeConeBeamReconstructionFilter);

  sart->SetInput(tomographySource->GetOutput());
  sart->SetInput(1, rei->GetOutput());
  sart->SetGeometry(geometry);
  constexpr unsigned int numberOfIterations = 1;
  sart->SetNumberOfIterations(numberOfIterations);
  ITK_TEST_SET_GET_VALUE(numberOfIterations, sart->GetNumberOfIterations());
  constexpr double lambda = 0.5;
  sart->SetLambda(lambda);
  ITK_TEST_SET_GET_VALUE(lambda, sart->GetLambda());

  // Parameters set to their default values
  constexpr bool enforcePositivity = false;
  sart->SetEnforcePositivity(enforcePositivity);
  ITK_TEST_SET_GET_VALUE(enforcePositivity, sart->GetEnforcePositivity());
  constexpr bool disableDisplacedDetectorFilter = false;
  sart->SetDisableDisplacedDetectorFilter(disableDisplacedDetectorFilter);
  ITK_TEST_SET_GET_VALUE(disableDisplacedDetectorFilter, sart->GetDisableDisplacedDetectorFilter());
  // Check the setter with a non-default value, then restore the default
  const SARTType::ProjectionPixelType defaultDivisionThreshold = sart->GetDivisionThreshold();
  const SARTType::ProjectionPixelType divisionThreshold = defaultDivisionThreshold + 1;
  sart->SetDivisionThreshold(divisionThreshold);
  ITK_TEST_SET_GET_VALUE(divisionThreshold, sart->GetDivisionThreshold());
  sart->SetDivisionThreshold(defaultDivisionThreshold);
  constexpr int resetNesterovEvery = 1;
  sart->SetResetNesterovEvery(resetNesterovEvery);
  ITK_TEST_SET_GET_VALUE(resetNesterovEvery, sart->GetResetNesterovEvery());

  std::cout << "\n\n****** Case 1: Voxel-Based Backprojector ******" << std::endl;

  sart->SetBackProjectionFilter(SARTType::BP_VOXELBASED);
  sart->SetForwardProjectionFilter(SARTType::FP_JOSEPH);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(sart->Update());

  CheckImageQuality<OutputImageType>(sart->GetOutput(), dsl->GetOutput(), 0.032, 28.6, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

  std::cout << "\n\n****** Case 2: Voxel-Based Backprojector, OS-SART with 2 projections per subset ******"
            << std::endl;

  sart->SetBackProjectionFilter(SARTType::BP_VOXELBASED);
  sart->SetForwardProjectionFilter(SARTType::FP_JOSEPH);
  constexpr unsigned int numberOfProjectionsPerSubset = 2;
  sart->SetNumberOfProjectionsPerSubset(numberOfProjectionsPerSubset);
  ITK_TEST_SET_GET_VALUE(numberOfProjectionsPerSubset, sart->GetNumberOfProjectionsPerSubset());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(sart->Update());

  CheckImageQuality<OutputImageType>(sart->GetOutput(), dsl->GetOutput(), 0.032, 28.6, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

  std::cout << "\n\n****** Case 3: Joseph Backprojector ******" << std::endl;
  sart->SetNumberOfProjectionsPerSubset(1);
  sart->SetBackProjectionFilter(SARTType::BP_JOSEPH);
  sart->SetForwardProjectionFilter(SARTType::FP_JOSEPH);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(sart->Update());

  CheckImageQuality<OutputImageType>(sart->GetOutput(), dsl->GetOutput(), 0.032, 28.6, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

#ifdef USE_CUDA
  std::cout << "\n\n****** Case 4: CUDA Voxel-Based Backprojector ******" << std::endl;

  sart->SetBackProjectionFilter(SARTType::BP_CUDAVOXELBASED);
  sart->SetForwardProjectionFilter(SARTType::FP_CUDARAYCAST);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(sart->Update());

  CheckImageQuality<OutputImageType>(sart->GetOutput(), dsl->GetOutput(), 0.032, 28.6, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;
#endif

  std::cout << "\n\n****** Case 5: Voxel-Based Backprojector and gating ******" << std::endl;

  sart->SetBackProjectionFilter(SARTType::BP_VOXELBASED);
  sart->SetForwardProjectionFilter(SARTType::FP_JOSEPH);

  // Generate arbitrary gating weights (select every third projection)
  std::vector<float> gatingWeights;
  for (unsigned int i = 0; i < NumberOfProjectionImages; i++)
  {
    if ((i % 3) == 0)
      gatingWeights.push_back(1);
    else
      gatingWeights.push_back(0);
  }
  sart->SetGatingWeights(gatingWeights);

  TRY_AND_EXIT_ON_ITK_EXCEPTION(sart->Update());

  CheckImageQuality<OutputImageType>(sart->GetOutput(), dsl->GetOutput(), 0.05, 23, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;


  return EXIT_SUCCESS;
}
