#include "itkRandomImageSource.h"
#include "itkImageFileReader.h"
#include "rtkConstantImageSource.h"
#include "rtkDrawSheppLoganFilter.h"
#include "rtkLaplacianImageFilter.h"
#include "rtkMacro.h"
#include "rtkTest.h"

#include <itkTestingMacros.h>

#ifdef USE_CUDA
#  include "rtkCudaLaplacianImageFilter.h"
#endif

/**
 * \file rtklaplaciantest.cxx
 *
 * \brief Tests whether the computation of the laplacian actually works
 *
 * This test generates a random volume and computes its laplacian.
 *
 * \author Cyril Mory
 */

int
rtklaplaciantest(int argc, char * argv[])
{
  if (argc < 2)
  {
    std::cerr << "Usage: " << std::endl;
    std::cerr << argv[0] << " reference.mha" << std::endl;
    return EXIT_FAILURE;
  }

  using OutputPixelType = float;
  constexpr unsigned int Dimension = 3;

#ifdef USE_CUDA
  using OutputImageType = itk::CudaImage<OutputPixelType, Dimension>;
#else
  using OutputImageType = itk::Image<OutputPixelType, Dimension>;
#endif

  // Constant image sources
  auto tomographySource = rtk::ConstantImageSource<OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(tomographySource, ConstantImageSource, ImageSource);
  auto origin = itk::MakePoint(-127., -127., -127.);
#if FAST_TESTS_NO_CHECKS
  auto size = itk::MakeSize(2, 2, 2);
  auto spacing = itk::MakeVector(254., 254., 254.);
#else
  auto size = itk::MakeSize(32, 32, 32);
  auto spacing = itk::MakeVector(8., 8., 8.);
#endif
  tomographySource->SetOrigin(origin);
  tomographySource->SetSpacing(spacing);
  tomographySource->SetSize(size);
  tomographySource->SetConstant(0.);

  // Generate a shepp logan phantom
  auto dsl = rtk::DrawSheppLoganFilter<OutputImageType, OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(dsl, DrawSheppLoganFilter, DrawGeometricPhantomImageFilter);
  dsl->SetInput(tomographySource->GetOutput());
  dsl->SetPhantomScale(128.);
  dsl->InPlaceOff();
  TRY_AND_EXIT_ON_ITK_EXCEPTION(dsl->Update());


  // Read a reference image
  auto readerRef = itk::ImageFileReader<OutputImageType>::New();
  readerRef->SetFileName(argv[1]);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(readerRef->Update());


  std::cout << "\n\n****** Case 1: CPU laplacian ******" << std::endl;

  // Create and set the laplacian filter
  auto laplacian = rtk::LaplacianImageFilter<OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(laplacian, LaplacianImageFilter, ImageToImageFilter);
  laplacian->SetInput(dsl->GetOutput());

  // Compute the laplacian of the shepp logan
  TRY_AND_EXIT_ON_ITK_EXCEPTION(laplacian->Update());

  // Compare the result with the reference
  CheckImageQuality<OutputImageType>(laplacian->GetOutput(), readerRef->GetOutput(), 0.00001, 15, 2.0);

  std::cout << "\n\nTest PASSED! " << std::endl;

#ifdef USE_CUDA
  std::cout << "\n\n****** Case 2: CUDA laplacian ******" << std::endl;

  // Create and set the laplacian filter
  using CUDALaplacianFilterType = rtk::CudaLaplacianImageFilter;
  auto cudaLaplacian = CUDALaplacianFilterType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(cudaLaplacian, CudaLaplacianImageFilter, LaplacianImageFilter);
  cudaLaplacian->SetInput(dsl->GetOutput());

  // Compute the laplacian of the shepp logan
  TRY_AND_EXIT_ON_ITK_EXCEPTION(cudaLaplacian->Update());

  // Compare the result with the reference
  CheckImageQuality<OutputImageType>(cudaLaplacian->GetOutput(), readerRef->GetOutput(), 0.00001, 15, 2.0);

  std::cout << "\n\nTest PASSED! " << std::endl;
#endif

  return EXIT_SUCCESS;
}
