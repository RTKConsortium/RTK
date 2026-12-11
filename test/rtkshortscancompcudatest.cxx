#include "rtkTest.h"
#include "rtkConstantImageSource.h"
#include "rtkCudaParkerShortScanImageFilter.h"
#include "rtkMacro.h"
#include "rtkSheppLoganPhantomFilter.h"

#include <itkImageRegionConstIterator.h>
#include <itkImageRegionSplitterDirection.h>
#include <itkStreamingImageFilter.h>
#include <itkTestingMacros.h>

/**
 * \file rtkshortscancompcudatest.cxx
 *
 * \brief Test rtk::CudaParkerShortScanImageFilter vs rtk::ParkerShortScanImageFilter
 *
 * This test compares weighted projections using CPU and Cuda implementations
 * of the filter for short scan handling in FBP.
 *
 * \author Simon Rit
 */

int
rtkshortscancompcudatest(int, char *[])
{
  constexpr unsigned int Dimension = 3;
  using OutputImageType = itk::CudaImage<float, Dimension>;


  // Constant image sources
  auto projSource = rtk::ConstantImageSource<OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(projSource, ConstantImageSource, ImageSource);
  auto origin = itk::MakePoint(-127., -3., 0.);
  auto size = itk::MakeSize(128, 4, 4);
  auto spacing = itk::MakeVector(2., 2., 2.);

  projSource->SetOrigin(origin);
  projSource->SetSpacing(spacing);
  projSource->SetSize(size);

  // Geometry
  auto geometry = rtk::ThreeDCircularProjectionGeometry::New();
  geometry->AddProjection(600., 700., 0., 84., 35, 23, 15, 21, 26);
  geometry->AddProjection(500., 800., 45., 21., 12, 16, 546, 14, 41);
  geometry->AddProjection(700., 900., 90., 68., 68, 54, 38, 35, 56);
  geometry->AddProjection(900., 1000., 135., 48., 35, 84, 10, 84, 59);

  // Projections
  auto slp = rtk::SheppLoganPhantomFilter<OutputImageType, OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(slp, SheppLoganPhantomFilter, ProjectGeometricPhantomImageFilter);
  slp->SetInput(projSource->GetOutput());
  slp->SetGeometry(geometry);
  slp->SetPhantomScale(116);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(slp->Update());

  for (int inPlace = 0; inPlace < 2; inPlace++)
  {
    std::cout << "\n\n****** Case " << inPlace * 2 << ": no streaming, ";
    if (!inPlace)
      std::cout << "not";
    std::cout << " in place ******" << std::endl;

    using CUDASSFType = rtk::CudaParkerShortScanImageFilter;
    auto cudassf = CUDASSFType::New();
    ITK_EXERCISE_BASIC_OBJECT_METHODS(cudassf, CudaParkerShortScanImageFilter, CudaInPlaceImageFilter);
    cudassf->SetInput(slp->GetOutput());
    cudassf->SetGeometry(geometry);
    cudassf->InPlaceOff();
    TRY_AND_EXIT_ON_ITK_EXCEPTION(cudassf->Update());

    using CPUSSFType = rtk::ParkerShortScanImageFilter<OutputImageType>;
    auto cpussf = CPUSSFType::New();
    ITK_EXERCISE_BASIC_OBJECT_METHODS(cpussf, ParkerShortScanImageFilter, InPlaceImageFilter);
    cpussf->SetInput(slp->GetOutput());
    cpussf->SetGeometry(geometry);
    cpussf->InPlaceOff();
    TRY_AND_EXIT_ON_ITK_EXCEPTION(cpussf->Update());

    CheckImageQuality<OutputImageType>(cudassf->GetOutput(), cpussf->GetOutput(), 1.e-5, 100, 1.);

    std::cout << "\n\n****** Case " << inPlace * 2 + 1 << ": with streaming, ";
    if (!inPlace)
      std::cout << "not";
    std::cout << " in place ******" << std::endl;

    // Idem with streaming
    cudassf = CUDASSFType::New();
    cudassf->SetInput(slp->GetOutput());
    cudassf->SetGeometry(geometry);
    cudassf->InPlaceOff();

    using StreamingType = itk::StreamingImageFilter<OutputImageType, OutputImageType>;
    auto streamingCUDA = StreamingType::New();
    streamingCUDA->SetInput(cudassf->GetOutput());
    streamingCUDA->SetNumberOfStreamDivisions(4);
    auto splitter = itk::ImageRegionSplitterDirection::New();
    splitter->SetDirection(2); // Splitting along direction 1, NOT 2
    streamingCUDA->SetRegionSplitter(splitter);
    TRY_AND_EXIT_ON_ITK_EXCEPTION(streamingCUDA->Update());

    cpussf = CPUSSFType::New();
    cpussf->SetInput(slp->GetOutput());
    cpussf->SetGeometry(geometry);
    cpussf->InPlaceOff();

    auto streamingCPU = StreamingType::New();
    streamingCPU->SetInput(cpussf->GetOutput());
    streamingCPU->SetNumberOfStreamDivisions(2);
    TRY_AND_EXIT_ON_ITK_EXCEPTION(streamingCPU->Update());

    CheckImageQuality<OutputImageType>(streamingCUDA->GetOutput(), streamingCPU->GetOutput(), 1.e-5, 100, 1.);
  }

  // Without short scan, the filter copies the requested region of its input.
  // Splitting along rows or projections gives different input and output pitches.
  auto fullScanGeometry = rtk::ThreeDCircularProjectionGeometry::New();
  for (unsigned int i = 0; i < 36; i++)
    fullScanGeometry->AddProjection(600., 700., i * 10.);
  auto fullScanSource = rtk::ConstantImageSource<OutputImageType>::New();
  fullScanSource->SetOrigin(origin);
  fullScanSource->SetSpacing(spacing);
  fullScanSource->SetSize(itk::MakeSize(128, 4, 36));
  auto fullScanProjections = rtk::SheppLoganPhantomFilter<OutputImageType, OutputImageType>::New();
  fullScanProjections->SetInput(fullScanSource->GetOutput());
  fullScanProjections->SetGeometry(fullScanGeometry);
  fullScanProjections->SetPhantomScale(116);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(fullScanProjections->Update());
  using StreamingType = itk::StreamingImageFilter<OutputImageType, OutputImageType>;
  for (unsigned int keptDirection : { 1, 2 })
  {
    std::cout << "\n\n****** Copy without short scan, streaming along direction " << 3 - keptDirection << " ******"
              << std::endl;
    auto cudassf = rtk::CudaParkerShortScanImageFilter::New();
    cudassf->SetInput(fullScanProjections->GetOutput());
    cudassf->SetGeometry(fullScanGeometry);
    cudassf->InPlaceOff();
    auto streaming = StreamingType::New();
    streaming->SetInput(cudassf->GetOutput());
    streaming->SetNumberOfStreamDivisions(4);
    auto splitter = itk::ImageRegionSplitterDirection::New();
    splitter->SetDirection(keptDirection); // Direction which is not split
    streaming->SetRegionSplitter(splitter);
    TRY_AND_EXIT_ON_ITK_EXCEPTION(streaming->Update());

    itk::ImageRegionConstIterator<OutputImageType> itOut(streaming->GetOutput(),
                                                         streaming->GetOutput()->GetLargestPossibleRegion());
    itk::ImageRegionConstIterator<OutputImageType> itIn(fullScanProjections->GetOutput(),
                                                        fullScanProjections->GetOutput()->GetLargestPossibleRegion());
    for (; !itOut.IsAtEnd(); ++itOut, ++itIn)
      ITK_TEST_EXPECT_EQUAL(itOut.Get(), itIn.Get());
  }

  // If all succeed
  std::cout << "\n\nTest PASSED! " << std::endl;
  return EXIT_SUCCESS;
}
