#include "rtkTest.h"
#include "rtkADMMTotalVariationConeBeamReconstructionFilter.h"
#include "rtkConstantImageSource.h"
#include "rtkDrawEllipsoidImageFilter.h"
#include "rtkPhaseGatingImageFilter.h"
#include "rtkRayEllipsoidIntersectionImageFilter.h"

#include "itkTestingMacros.h"

#ifdef USE_CUDA
#  include "itkCudaImage.h"
#endif

/**
 * \file rtkadmmtotalvariationtest.cxx
 *
 * \brief Functional test for ADMMTotalVariation reconstruction
 *
 * This test generates the projections of an ellipsoid and reconstructs the CT
 * image using the ADMMTotalVariation algorithm with different backprojectors (Voxel-Based,
 * Joseph). The generated results are compared to the
 * expected results (analytical calculation).
 *
 * \author Cyril Mory
 */

int
rtkadmmtotalvariationtest(int argc, char * argv[])
{
  if (argc < 3)
  {
    std::cerr << "Usage: " << std::endl;
    std::cerr << argv[0] << " phases.txt phases_light.txt" << std::endl;
    return EXIT_FAILURE;
  }

  using OutputPixelType = float;
  constexpr unsigned int Dimension = 3;

#ifdef USE_CUDA
  using OutputImageType = itk::CudaImage<OutputPixelType, Dimension>;
#else
  using OutputImageType = itk::Image<OutputPixelType, Dimension>;
#endif

#if FAST_TESTS_NO_CHECKS
  constexpr unsigned int NumberOfProjectionImages = 3;
#else
  constexpr unsigned int NumberOfProjectionImages = 90;
#endif


  // Constant image sources
  using ConstantImageSourceType = rtk::ConstantImageSource<OutputImageType>;

  auto tomographySource = ConstantImageSourceType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(tomographySource, ConstantImageSource, ImageSource);

  auto origin = itk::MakePoint(-127., -127., -127.);
#if FAST_TESTS_NO_CHECKS
  auto spacing = itk::MakeVector(252., 252., 252.);
  auto size = itk::MakeSize(2, 2, 2);
#else
  auto spacing = itk::MakeVector(4., 4., 4.);
  auto size = itk::MakeSize(64, 64, 64);
#endif
  tomographySource->SetOrigin(origin);
  tomographySource->SetSpacing(spacing);
  tomographySource->SetSize(size);
  tomographySource->SetConstant(0.);

  auto projectionsSource = ConstantImageSourceType::New();
  origin = itk::MakePoint(-255., -255., -255.);
#if FAST_TESTS_NO_CHECKS
  spacing = itk::MakeVector(504., 504., 504.);
  size = itk::MakeSize(2, 2, NumberOfProjectionImages);
#else
  spacing = itk::MakeVector(8., 8., 8.);
  size = itk::MakeSize(64, 64, NumberOfProjectionImages);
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

  auto semiprincipalaxis = itk::MakeVector(90., 90., 90.);
  auto center = itk::MakePoint(0., 0., 0.);

  constexpr REIType::ScalarType angle = 0.;
  rei->SetAngle(angle);
  ITK_TEST_SET_GET_VALUE(angle, rei->GetAngle());
  constexpr REIType::ScalarType density = 1.;
  rei->SetDensity(density);
  ITK_TEST_SET_GET_VALUE(density, rei->GetDensity());
  rei->SetCenter(center);
  ITK_TEST_SET_GET_VALUE(center, rei->GetCenter());
  rei->SetAxis(semiprincipalaxis);
  ITK_TEST_SET_GET_VALUE(semiprincipalaxis, rei->GetAxis());
  ITK_TEST_EXPECT_TRUE(rei->GetPlaneDirections().empty());
  ITK_TEST_EXPECT_TRUE(rei->GetPlanePositions().empty());

  rei->SetInput(projectionsSource->GetOutput());
  rei->SetGeometry(geometry);

  // Update
  TRY_AND_EXIT_ON_ITK_EXCEPTION(rei->Update());

  // Create REFERENCE object (3D ellipsoid).
  auto dsl = rtk::DrawEllipsoidImageFilter<OutputImageType, OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(dsl, DrawEllipsoidImageFilter, DrawConvexImageFilter);

  dsl->SetInput(tomographySource->GetOutput());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(dsl->Update())

  // ADMMTotalVariation reconstruction filtering
  using ADMMTotalVariationType = rtk::ADMMTotalVariationConeBeamReconstructionFilter<OutputImageType>;
  auto admmtotalvariation = ADMMTotalVariationType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(
    admmtotalvariation, ADMMTotalVariationConeBeamReconstructionFilter, IterativeConeBeamReconstructionFilter);

  admmtotalvariation->SetInput(tomographySource->GetOutput());
  admmtotalvariation->SetInput(1, rei->GetOutput());
  admmtotalvariation->SetGeometry(geometry);
  constexpr float alpha = 100;
  admmtotalvariation->SetAlpha(alpha);
  ITK_TEST_SET_GET_VALUE(alpha, admmtotalvariation->GetAlpha());
  constexpr float beta = 1000;
  admmtotalvariation->SetBeta(beta);
  ITK_TEST_SET_GET_VALUE(beta, admmtotalvariation->GetBeta());
  constexpr float alIterations = 3;
  admmtotalvariation->SetAL_iterations(alIterations);
  ITK_TEST_SET_GET_VALUE(alIterations, admmtotalvariation->GetAL_iterations());
  constexpr float cgIterations = 2;
  admmtotalvariation->SetCG_iterations(cgIterations);
  ITK_TEST_SET_GET_VALUE(cgIterations, admmtotalvariation->GetCG_iterations());
  constexpr bool disableDisplacedDetectorFilter = false;
  admmtotalvariation->SetDisableDisplacedDetectorFilter(disableDisplacedDetectorFilter);
  ITK_TEST_SET_GET_VALUE(disableDisplacedDetectorFilter, admmtotalvariation->GetDisableDisplacedDetectorFilter());

  // Accessors of the base class, set to their default values
  constexpr double sigmaZero = 1.5417233052142099;
  admmtotalvariation->SetSigmaZero(sigmaZero);
  ITK_TEST_SET_GET_VALUE(sigmaZero, admmtotalvariation->GetSigmaZero());
  constexpr double alphaPSF = 0.016241189545787734;
  admmtotalvariation->SetAlphaPSF(alphaPSF);
  ITK_TEST_SET_GET_VALUE(alphaPSF, admmtotalvariation->GetAlphaPSF());
  constexpr double sigmaZeroY = itk::NumericTraits<double>::max();
  admmtotalvariation->SetSigmaZeroY(sigmaZeroY);
  ITK_TEST_SET_GET_VALUE(sigmaZeroY, admmtotalvariation->GetSigmaZeroY());
  constexpr double alphaPSFY = itk::NumericTraits<double>::max();
  admmtotalvariation->SetAlphaPSFY(alphaPSFY);
  ITK_TEST_SET_GET_VALUE(alphaPSFY, admmtotalvariation->GetAlphaPSFY());
  constexpr double stepSize = 1.;
  admmtotalvariation->SetStepSize(stepSize);
  ITK_TEST_SET_GET_VALUE(stepSize, admmtotalvariation->GetStepSize());

  // In all cases except CUDA, use the Joseph forward projector
  admmtotalvariation->SetForwardProjectionFilter(ADMMTotalVariationType::FP_JOSEPH);

  std::cout << "\n\n****** Case 1: Voxel-Based Backprojector ******" << std::endl;

  admmtotalvariation->SetBackProjectionFilter(ADMMTotalVariationType::BP_VOXELBASED);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(admmtotalvariation->Update());

  CheckImageQuality<OutputImageType>(admmtotalvariation->GetOutput(), dsl->GetOutput(), 0.05, 23, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

  std::cout << "\n\n****** Case 2: Joseph Backprojector ******" << std::endl;

  admmtotalvariation->SetBackProjectionFilter(ADMMTotalVariationType::BP_JOSEPH);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(admmtotalvariation->Update());

  CheckImageQuality<OutputImageType>(admmtotalvariation->GetOutput(), dsl->GetOutput(), 0.05, 23, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

#ifdef USE_CUDA
  std::cout << "\n\n****** Case 3: CUDA Voxel-Based Backprojector and CUDA Forward projector ******" << std::endl;

  admmtotalvariation->SetForwardProjectionFilter(ADMMTotalVariationType::FP_CUDARAYCAST);
  admmtotalvariation->SetBackProjectionFilter(ADMMTotalVariationType::BP_CUDAVOXELBASED);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(admmtotalvariation->Update());

  CheckImageQuality<OutputImageType>(admmtotalvariation->GetOutput(), dsl->GetOutput(), 0.05, 23, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;
#endif

  std::cout << "\n\n****** Voxel-Based Backprojector and gating ******" << std::endl;

  admmtotalvariation->SetForwardProjectionFilter(ADMMTotalVariationType::FP_JOSEPH);
  admmtotalvariation->SetBackProjectionFilter(ADMMTotalVariationType::BP_VOXELBASED);

  // Generate arbitrary gating weights (select every third projection)
  auto phaseGating = rtk::PhaseGatingImageFilter<OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(phaseGating, PhaseGatingImageFilter, SubSelectImageFilter);

#if FAST_TESTS_NO_CHECKS
  const std::string phasesFileName = argv[2];
#else
  const std::string phasesFileName = argv[1];
#endif
  phaseGating->SetPhasesFileName(phasesFileName);
  ITK_TEST_SET_GET_VALUE(phasesFileName, phaseGating->GetPhasesFileName());
  constexpr float gatingWindowWidth = 0.20;
  phaseGating->SetGatingWindowWidth(gatingWindowWidth);
  ITK_TEST_SET_GET_VALUE(gatingWindowWidth, phaseGating->GetGatingWindowWidth());
  constexpr int gatingWindowShape = 0; // Rectangular
  phaseGating->SetGatingWindowShape(gatingWindowShape);
  ITK_TEST_SET_GET_VALUE(gatingWindowShape, phaseGating->GetGatingWindowShape());
  constexpr float gatingWindowCenter = 0.70;
  phaseGating->SetGatingWindowCenter(gatingWindowCenter);
  ITK_TEST_SET_GET_VALUE(gatingWindowCenter, phaseGating->GetGatingWindowCenter());
  phaseGating->SetInputProjectionStack(rei->GetOutput());
  phaseGating->SetInputGeometry(geometry);
  phaseGating->Update();

  admmtotalvariation->SetInput(1, phaseGating->GetOutput());
  admmtotalvariation->SetGeometry(phaseGating->GetOutputGeometry());
  admmtotalvariation->SetGatingWeights(phaseGating->GetGatingWeightsOnSelectedProjections());

  TRY_AND_EXIT_ON_ITK_EXCEPTION(admmtotalvariation->Update());

  CheckImageQuality<OutputImageType>(admmtotalvariation->GetOutput(), dsl->GetOutput(), 0.05, 23, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;


  return EXIT_SUCCESS;
}
