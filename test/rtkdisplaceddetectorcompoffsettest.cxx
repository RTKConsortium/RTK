#include "rtkTest.h"
#include "rtkConstantImageSource.h"
#include "rtkDisplacedDetectorForOffsetFieldOfViewImageFilter.h"
#include "rtkDisplacedDetectorImageFilter.h"
#include "rtkMacro.h"
#include "rtkSheppLoganPhantomFilter.h"

#include <itkStreamingImageFilter.h>
#include <itkTestingMacros.h>

/**
 * \file rtkdisplaceddetectorcompcudatest.cxx
 *
 * \brief Test rtk::CudaDisplacedDetectorImageFilter vs rtk::DisplacedDetectorImageFilter
 *
 * This test compares weighted projections using CPU and Cuda implementations
 * of the filter for displaced detector handling in FBP.
 *
 * \author Simon Rit
 */

int
rtkdisplaceddetectorcompoffsettest(int, char *[])
{
  constexpr unsigned int Dimension = 3;
  using OutputImageType = itk::Image<float, Dimension>;

  // Constant image sources
  auto projSource = rtk::ConstantImageSource<OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(projSource, ConstantImageSource, ImageSource);
  projSource->SetOrigin(itk::MakePoint(-508., -3., 0.));
  projSource->SetSpacing(itk::MakeVector(8., 2., 2.));
  projSource->SetSize(itk::MakeSize(128, 4, 4));

  // Geometry
  auto geometry = rtk::ThreeDCircularProjectionGeometry::New();
  geometry->AddProjection(600., 560., 0., 3., 0., 0., 0., 2., 0.);
  geometry->AddProjection(500., 545., 90., 2., 0., 0., 0., 4., 0.);
  geometry->AddProjection(700., 790., 180., 8., 0., 0., 0., 5., 0.);
  geometry->AddProjection(900., 935., 270., 4., 0., 0., 0., 8., 0.);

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

    using OffsetDDFType = rtk::DisplacedDetectorForOffsetFieldOfViewImageFilter<OutputImageType>;
    auto cudaddf = OffsetDDFType::New();
    ITK_EXERCISE_BASIC_OBJECT_METHODS(
      cudaddf, DisplacedDetectorForOffsetFieldOfViewImageFilter, DisplacedDetectorImageFilter);
    cudaddf->SetInput(slp->GetOutput());
    cudaddf->SetGeometry(geometry);
    cudaddf->InPlaceOff();
    TRY_AND_EXIT_ON_ITK_EXCEPTION(cudaddf->Update());

    using CPUDDFType = rtk::DisplacedDetectorImageFilter<OutputImageType>;
    auto cpuddf = CPUDDFType::New();
    ITK_EXERCISE_BASIC_OBJECT_METHODS(cpuddf, DisplacedDetectorImageFilter, InPlaceImageFilter);
    cpuddf->SetInput(slp->GetOutput());
    cpuddf->SetGeometry(geometry);
    cpuddf->InPlaceOff();
    TRY_AND_EXIT_ON_ITK_EXCEPTION(cpuddf->Update());

    CheckImageQuality<OutputImageType>(cudaddf->GetOutput(), cpuddf->GetOutput(), 1.e-6, 100, 1.);

    std::cout << "\n\n****** Case " << inPlace * 2 + 1 << ": with streaming, ";
    if (!inPlace)
      std::cout << "not";
    std::cout << " in place ******" << std::endl;

    // Idem with streaming
    cudaddf = OffsetDDFType::New();
    cudaddf->SetInput(slp->GetOutput());
    cudaddf->SetGeometry(geometry);
    cudaddf->InPlaceOff();

    using StreamingType = itk::StreamingImageFilter<OutputImageType, OutputImageType>;
    auto streamingCUDA = StreamingType::New();
    streamingCUDA->SetInput(cudaddf->GetOutput());
    streamingCUDA->SetNumberOfStreamDivisions(2);
    TRY_AND_EXIT_ON_ITK_EXCEPTION(streamingCUDA->Update());

    cpuddf = CPUDDFType::New();
    cpuddf->SetInput(slp->GetOutput());
    cpuddf->SetGeometry(geometry);
    cpuddf->InPlaceOff();

    auto streamingCPU = StreamingType::New();
    streamingCPU->SetInput(cpuddf->GetOutput());
    streamingCPU->SetNumberOfStreamDivisions(2);
    TRY_AND_EXIT_ON_ITK_EXCEPTION(streamingCPU->Update());

    CheckImageQuality<OutputImageType>(streamingCUDA->GetOutput(), streamingCPU->GetOutput(), 1.e-6, 100, 1.);
  }
  {
    constexpr double minOffset = -16.;
    constexpr double maxOffset = 12.;

    std::cout << "\n\n****** Case 4: manual offsets are not supported ******" << std::endl;

    using OffsetDDFType = rtk::DisplacedDetectorForOffsetFieldOfViewImageFilter<OutputImageType>;
    auto cudaddf = OffsetDDFType::New();
    cudaddf->SetInput(slp->GetOutput());
    cudaddf->SetGeometry(geometry);
    cudaddf->SetOffsets(minOffset, maxOffset);
    ITK_TEST_SET_GET_VALUE(minOffset, cudaddf->GetMinimumOffset());
    ITK_TEST_SET_GET_VALUE(maxOffset, cudaddf->GetMaximumOffset());
    cudaddf->InPlaceOff();
    ITK_TRY_EXPECT_EXCEPTION(cudaddf->Update());
  }

  // If all succeed
  std::cout << "\n\nTest PASSED! " << std::endl;
  return EXIT_SUCCESS;
}
