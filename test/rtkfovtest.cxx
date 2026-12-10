#include <itkBinaryThresholdImageFilter.h>
#include <itkImageRegionConstIterator.h>
#include <itkTestingMacros.h>

#include "rtkBackProjectionImageFilter.h"
#include "rtkConstantImageSource.h"
#include "rtkFieldOfViewImageFilter.h"
#include "rtkMacro.h"
#include "rtkTest.h"

/**
 * \file rtkfovtest.cxx
 *
 * \brief Functional test for classes in charge of creating a FOV (Field Of
 * View) mask
 *
 * This test generates a FOV mask that can be used after a reconstruction.
 * The generated results are compared to the expected results, which are
 * created with a threshold in the backprojection images of the volume.
 *
 * \author Simon Rit and Marc Vila
 */

int
rtkfovtest(int, char *[])
{
  constexpr unsigned int Dimension = 3;
  using OutputImageType = itk::Image<float, Dimension>;
#if FAST_TESTS_NO_CHECKS
  constexpr unsigned int NumberOfProjectionImages = 3;
#else
  constexpr unsigned int NumberOfProjectionImages = 180;
#endif

  // Constant image sources
  using ConstantImageSourceType = rtk::ConstantImageSource<OutputImageType>;

  // FOV filter Input Volume, it is used as the input to create the fov mask.
  auto fovInput = ConstantImageSourceType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(fovInput, ConstantImageSource, ImageSource);
  auto origin = itk::MakePoint(-127., -127., -127.);
#if FAST_TESTS_NO_CHECKS
  auto size = itk::MakeSize(2, 2, 2);
  auto spacing = itk::MakeVector(254., 254., 254.);
#else
  auto size = itk::MakeSize(128, 128, 128);
  auto spacing = itk::MakeVector(2., 2., 2.);
#endif


  fovInput->SetOrigin(origin);
  fovInput->SetSpacing(spacing);
  fovInput->SetSize(size);
  fovInput->SetConstant(1.);

  // BP volume
  auto bpInput = ConstantImageSourceType::New();
  bpInput->SetOrigin(origin);
  bpInput->SetSpacing(spacing);
  bpInput->SetSize(size);

  // BackProjection Input Projections, it is used as the input to create the fov mask.
  auto projectionsSource = ConstantImageSourceType::New();
  origin.Fill(-254.);
#if FAST_TESTS_NO_CHECKS
  size = itk::MakeSize(2, 2, NumberOfProjectionImages);
  spacing = itk::MakeVector(508., 508., 508.);
#else
  size = itk::MakeSize(128, 128, NumberOfProjectionImages);
  spacing = itk::MakeVector(4., 4., 4.);
#endif
  projectionsSource->SetOrigin(origin);
  projectionsSource->SetSpacing(spacing);
  projectionsSource->SetSize(size);
  projectionsSource->SetConstant(1.);

  std::cout << "\n\n****** Case 1: centered detector ******" << std::endl;

  // Geometry
  auto geometry = rtk::ThreeDCircularProjectionGeometry::New();
  for (unsigned int noProj = 0; noProj < NumberOfProjectionImages; noProj++)
    geometry->AddProjection(600, 1200., noProj * 360. / NumberOfProjectionImages);

  // FOV
  auto fov = rtk::FieldOfViewImageFilter<OutputImageType, OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(fov, FieldOfViewImageFilter, InPlaceImageFilter);
  fov->SetInput(0, fovInput->GetOutput());
  fov->SetProjectionsStack(projectionsSource->GetOutput());
  ITK_TEST_EXPECT_EQUAL(fov->GetProjectionsStack(), projectionsSource->GetOutput());
  fov->SetGeometry(geometry);
  // Default values: the input data is kept inside the FOV and set to 0 outside
  constexpr bool mask = false;
  fov->SetMask(mask);
  ITK_TEST_SET_GET_VALUE(mask, fov->GetMask());
  constexpr double insideValue = 1.;
  fov->SetInsideValue(insideValue);
  ITK_TEST_SET_GET_VALUE(insideValue, fov->GetInsideValue());
  constexpr double outsideValue = 0.;
  fov->SetOutsideValue(outsideValue);
  ITK_TEST_SET_GET_VALUE(outsideValue, fov->GetOutsideValue());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(fov->Update());

  // Only the information of the projections is required by the FOV filter
  if (projectionsSource->GetOutput()->GetBufferedRegion().GetNumberOfPixels() != 0)
  {
    std::cerr << "Test FAILED! The FOV filter has updated the projections." << std::endl;
    return EXIT_FAILURE;
  }

  // Backprojection reconstruction filter
  auto bp = rtk::BackProjectionImageFilter<OutputImageType, OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(bp, BackProjectionImageFilter, InPlaceImageFilter);
  bp->SetInput(0, bpInput->GetOutput());
  bp->SetInput(1, projectionsSource->GetOutput());
  bp->SetGeometry(geometry.GetPointer());

  // Thresholded to the number of projections
  auto threshold = itk::BinaryThresholdImageFilter<OutputImageType, OutputImageType>::New();
  threshold->SetInput(bp->GetOutput());
  threshold->SetOutsideValue(0.);
  threshold->SetLowerThreshold(NumberOfProjectionImages - 0.01);
  threshold->SetUpperThreshold(NumberOfProjectionImages + 0.01);
  threshold->SetInsideValue(1.);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(threshold->Update());

  CheckImageQuality<OutputImageType>(fov->GetOutput(), threshold->GetOutput(), 0.02, 23.5, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

  std::cout << "\n\n****** Case 2: offset detector ******" << std::endl;

  origin[0] = -54.;
  projectionsSource->SetOrigin(origin);
  size[0] = 78;
  projectionsSource->SetSize(size);

  // The FOV must be updated when the projections are modified
  const itk::ModifiedTimeType updateTime = fov->GetOutput()->GetUpdateMTime();
  TRY_AND_EXIT_ON_ITK_EXCEPTION(fov->Update());
  if (fov->GetOutput()->GetUpdateMTime() == updateTime)
  {
    std::cerr << "Test FAILED! The FOV has not been updated after modifying the projections." << std::endl;
    return EXIT_FAILURE;
  }

  constexpr bool displacedDetector = true;
  fov->SetDisplacedDetector(displacedDetector);
  ITK_TEST_SET_GET_VALUE(displacedDetector, fov->GetDisplacedDetector());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(fov->Update());

  CheckImageQuality<OutputImageType>(fov->GetOutput(), threshold->GetOutput(), 0.02, 23.5, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

  return EXIT_SUCCESS;
}
