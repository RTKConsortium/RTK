#include "rtkTest.h"
#include "rtkConstantImageSource.h"
#include "rtkDrawEllipsoidImageFilter.h"
#include "rtkJosephForwardAttenuatedProjectionImageFilter.h"
#include "rtkThreeDCircularProjectionGeometryXMLFile.h"
#include "rtkZengForwardProjectionImageFilter.h"
#ifdef USE_CUDA
#  include "rtkCudaZengForwardProjectionImageFilter.h"
#endif
#include <cmath>
#include <itkImageRegionIterator.h>
#include <itkImageRegionSplitterDirection.h>
#include <itkTestingMacros.h>

/**
 * \file rtkzengforwardprojectiontest.cxx
 *
 * \brief Functional test for forward projection
 *
 * The test projects a volume filled with ones. The forward projector should
 * then return the intersection of the ray with the box and it is compared
 * with the analytical intersection of a box with a ray.
 *
 * \author Antoine Robert
 */

int
rtkzengforwardprojectiontest(int, char *[])
{
  constexpr unsigned int Dimension = 3;
  using OutputPixelType = float;

#if FAST_TESTS_NO_CHECKS
  constexpr unsigned int NumberOfProjectionImages = 3;
#else
  constexpr unsigned int NumberOfProjectionImages = 20;
#endif

  // Constant image sources
#ifdef USE_CUDA
  using ImageType = itk::CudaImage<OutputPixelType, Dimension>;
#else
  using ImageType = itk::Image<OutputPixelType, Dimension>;
#endif
  using ConstantImageSourceType = rtk::ConstantImageSource<ImageType>;
  constexpr double att = 0.0154;
  // Create Joseph Forward Projector volume input.
  auto origin = itk::MakePoint(-126., -126., -126.);
#if FAST_TESTS_NO_CHECKS
  auto size = itk::MakeSize(2, 2, 2);
  auto spacing = itk::MakeVector(252., 252., 252.);
#else
  auto size = itk::MakeSize(33, 33, 33);
  auto spacing = itk::MakeVector(8., 8., 8.);
#endif

  auto tomographySource = ConstantImageSourceType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(tomographySource, ConstantImageSource, ImageSource);
  tomographySource->SetOrigin(origin);
  tomographySource->SetSpacing(spacing);
  tomographySource->SetSize(size);
  tomographySource->SetConstant(0.);

  auto attenuationInput = ConstantImageSourceType::New();
  attenuationInput->SetOrigin(origin);
  attenuationInput->SetSpacing(spacing);
  attenuationInput->SetSize(size);
  attenuationInput->SetConstant(att);


  // Initialization Volume, it is used in the Zeng Forward Projector and in the Joseph Attenuated Projector
  auto projInput = ConstantImageSourceType::New();
  size[2] = NumberOfProjectionImages;
  projInput->SetOrigin(origin);
  projInput->SetSpacing(spacing);
  projInput->SetSize(size);
  projInput->SetConstant(0.);
  projInput->Update();


  auto volInput = rtk::DrawEllipsoidImageFilter<ImageType, ImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(volInput, DrawEllipsoidImageFilter, DrawConvexImageFilter);
  auto axis_vol = itk::MakeVector(32., 32., 32.);
  auto center_vol = itk::MakePoint(0., 0., 0.);
  volInput->SetInput(tomographySource->GetOutput());
  volInput->SetCenter(center_vol);
  volInput->SetAxis(axis_vol);
  volInput->SetDensity(1);
  volInput->Update();

  // Zeng Forward Projection filter

#ifdef USE_CUDA
  auto jfp = rtk::CudaZengForwardProjectionImageFilter::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(jfp, CudaZengForwardProjectionImageFilter, CudaInPlaceImageFilter);
#else
  auto jfp = rtk::ZengForwardProjectionImageFilter<ImageType, ImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(jfp, ZengForwardProjectionImageFilter, ForwardProjectionImageFilter);
#endif
  jfp->InPlaceOff();
  jfp->SetInput(projInput->GetOutput());
  jfp->SetInput(1, volInput->GetOutput());
  jfp->SetInput(2, attenuationInput->GetOutput());

  // Joseph Forward Attenuated Projection filter
  auto attjfp = rtk::JosephForwardAttenuatedProjectionImageFilter<ImageType, ImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(
    attjfp, JosephForwardAttenuatedProjectionImageFilter, JosephForwardProjectionImageFilter);
  attjfp->InPlaceOff();
  attjfp->SetInput(projInput->GetOutput());
  attjfp->SetInput(1, volInput->GetOutput());
  attjfp->SetInput(2, attenuationInput->GetOutput());

  auto geometry = rtk::ThreeDCircularProjectionGeometry::New();
  for (unsigned int i = 0; i < NumberOfProjectionImages; i++)
  {
    geometry->AddProjection(500, 0, i * 360. / NumberOfProjectionImages, 16., 12.);
  }

  attjfp->SetGeometry(geometry);
  attjfp->Update();

  jfp->SetGeometry(geometry);
  jfp->SetAlpha(0.);
  jfp->SetSigmaZero(0.);
  jfp->Update();

#ifdef USE_CUDA
  if (!jfp->GetOutput()->GetCudaDataManager()->IsCPUBufferDirty())
  {
    std::cerr << "CUDA Zeng output was unexpectedly synchronized back to the CPU." << std::endl;
    return EXIT_FAILURE;
  }
#endif

  CheckImageQuality<ImageType>(jfp->GetOutput(), attjfp->GetOutput(), 0.1, 44.0, 255.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

  return EXIT_SUCCESS;
}
