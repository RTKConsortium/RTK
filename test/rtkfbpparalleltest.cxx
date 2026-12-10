#include <itkImageRegionConstIterator.h>
#include <itkImageRegionSplitterDirection.h>
#include <itkStreamingImageFilter.h>
#include <itkTestingMacros.h>

#include "rtkConstantImageSource.h"
#include "rtkDrawSheppLoganFilter.h"
#include "rtkFieldOfViewImageFilter.h"
#include "rtkSheppLoganPhantomFilter.h"
#include "rtkTest.h"

#ifdef USE_CUDA
#  include "rtkCudaFDKConeBeamReconstructionFilter.h"
#else
#  include "rtkFDKConeBeamReconstructionFilter.h"
#endif

/**
 * \file rtkfdktest.cxx
 *
 * \brief Functional test for classes performing parallel FBP
 *
 * This test generates the projections of a simulated Shepp-Logan phantom.
 * A CT image is reconstructed from each set of generated projection images
 * using the FDK algorithm and the reconstructed CT image is compared to the
 * expected results which is analytically computed.
 *
 * \author Simon Rit and Marc Vila
 */

int
rtkfbpparalleltest(int, char *[])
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
  constexpr unsigned int NumberOfProjectionImages = 180;
#endif

  // Constant image sources
  using ConstantImageSourceType = rtk::ConstantImageSource<OutputImageType>;
  auto origin = itk::MakePoint(-127., -127., -127.);
#if FAST_TESTS_NO_CHECKS
  auto size = itk::MakeSize(32, 32, 32);
  auto spacing = itk::MakeVector(8., 8., 8.);
#else
  auto size = itk::MakeSize(128, 128, 128);
  auto spacing = itk::MakeVector(2., 2., 2.);
#endif
  auto tomographySource = ConstantImageSourceType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(tomographySource, ConstantImageSource, ImageSource);
  tomographySource->SetOrigin(origin);
  tomographySource->SetSpacing(spacing);
  tomographySource->SetSize(size);
  tomographySource->SetConstant(0.);

  auto projectionsSource = ConstantImageSourceType::New();
  size[2] = NumberOfProjectionImages;
  projectionsSource->SetOrigin(origin);
  projectionsSource->SetSpacing(spacing);
  projectionsSource->SetSize(size);
  projectionsSource->SetConstant(0.);

  // Geometry object
  auto geometry = rtk::ThreeDCircularProjectionGeometry::New();
  for (unsigned int noProj = 0; noProj < NumberOfProjectionImages; noProj++)
    geometry->AddProjection(600., 0., noProj * 360. / NumberOfProjectionImages, 0, 0, 0, 0, 20, 15);

  // Shepp Logan projections filter
  auto slp = rtk::SheppLoganPhantomFilter<OutputImageType, OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(slp, SheppLoganPhantomFilter, ProjectGeometricPhantomImageFilter);
  slp->SetInput(projectionsSource->GetOutput());
  slp->SetGeometry(geometry);
  slp->SetPhantomScale(116);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(slp->Update());

  // Create a reference object (in this case a 3D phantom reference).
  auto dsl = rtk::DrawSheppLoganFilter<OutputImageType, OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(dsl, DrawSheppLoganFilter, DrawGeometricPhantomImageFilter);
  dsl->SetInput(tomographySource->GetOutput());
  dsl->SetPhantomScale(116);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(dsl->Update())

  // FDK reconstruction filtering
#ifdef USE_CUDA
  using FDKType = rtk::CudaFDKConeBeamReconstructionFilter;
#else
  using FDKType = rtk::FDKConeBeamReconstructionFilter<OutputImageType>;
#endif
  auto feldkamp = FDKType::New();
#ifdef USE_CUDA
  ITK_EXERCISE_BASIC_OBJECT_METHODS(feldkamp, CudaFDKConeBeamReconstructionFilter, FDKConeBeamReconstructionFilter);
#else
  ITK_EXERCISE_BASIC_OBJECT_METHODS(feldkamp, FDKConeBeamReconstructionFilter, InPlaceImageFilter);
#endif
  feldkamp->SetInput(0, tomographySource->GetOutput());
  feldkamp->SetInput(1, slp->GetOutput());
  feldkamp->SetGeometry(geometry);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(feldkamp->Update());


  // FOV
  auto fov = rtk::FieldOfViewImageFilter<OutputImageType, OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(fov, FieldOfViewImageFilter, InPlaceImageFilter);
  fov->SetInput(0, feldkamp->GetOutput());
  fov->SetProjectionsStack(slp->GetOutput());
  fov->SetGeometry(geometry);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(fov->Update());

  CheckImageQuality<OutputImageType>(fov->GetOutput(), dsl->GetOutput(), 0.03, 26, 2.0);
  std::cout << "Test PASSED! " << std::endl;
  return EXIT_SUCCESS;
}
