#include "rtkTest.h"
#include "rtkCudaRayBoxIntersectionImageFilter.h"
#include "itkTestingMacros.h"

#include <itkImageRegionIteratorWithIndex.h>
#include <itkImageRegionSplitterDirection.h>
#include <itkStreamingImageFilter.h>

#include <algorithm>
#include <cmath>

/**
 * \file rtkrayboxintersectioncompcudatest.cxx
 *
 * \brief Test rtk::CudaRayBoxIntersectionImageFilter vs rtk::RayBoxIntersectionImageFilter
 *
 * The GPU must give exactly the same values as the CPU filter, for several geometries, boxes and
 * regions, including streaming and running in place. Geometries and settings that the GPU does
 * not handle use the CPU filter.
 */

namespace
{
using ImageType = itk::CudaImage<float, 3>;
using CPUFilterType = rtk::RayBoxIntersectionImageFilter<ImageType, ImageType>;
using GeometryType = rtk::ThreeDCircularProjectionGeometry;

// Projections that do not start at index 0 in the detector, with distinct values to which the
// intersection lengths are added. Column 32 is at x = 0.
ImageType::Pointer
MakeProjections(unsigned int numberOfProjections)
{
  auto projections = ImageType::New();
  projections->SetRegions(itk::ImageRegion<3>({ { 3, -2, 0 } }, { { 61, 37, numberOfProjections } }));
  projections->SetOrigin(itk::MakePoint(-64., -48.75, 0.));
  projections->SetSpacing(itk::MakeVector(2., 2.5, 1.));
  projections->Allocate();
  for (itk::ImageRegionIteratorWithIndex<ImageType> it(projections, projections->GetBufferedRegion()); !it.IsAtEnd();
       ++it)
    it.Set(0.25f * static_cast<float>((it.GetIndex()[0] + 3 * it.GetIndex()[1] + 7 * it.GetIndex()[2]) % 11));
  return projections;
}

// Run the CUDA and the CPU filters with the same settings on two copies of the projections,
// possibly streamed along a direction, and check that their outputs are identical.
template <typename TConfigure>
int
Compare(const GeometryType * geometry, TConfigure configure, int streamingDirection = -1, bool inPlace = false)
{
  const CPUFilterType::Pointer    filters[] = { rtk::CudaRayBoxIntersectionImageFilter::New(), CPUFilterType::New() };
  std::vector<ImageType::Pointer> outputs;
  for (const auto & filter : filters)
  {
    filter->SetInput(MakeProjections(geometry->GetGantryAngles().size()));
    filter->SetGeometry(geometry);
    filter->SetInPlace(inPlace);
    configure(filter);
    if (streamingDirection < 0)
    {
      filter->Update();
      outputs.push_back(filter->GetOutput());
      continue;
    }
    auto splitter = itk::ImageRegionSplitterDirection::New();
    splitter->SetDirection(3 - streamingDirection); // The highest other direction is split
    auto streaming = itk::StreamingImageFilter<ImageType, ImageType>::New();
    streaming->SetInput(filter->GetOutput());
    streaming->SetRegionSplitter(splitter);
    streaming->SetNumberOfStreamDivisions(3);
    streaming->Update();
    outputs.push_back(streaming->GetOutput());
  }
  ITK_TEST_EXPECT_EQUAL(outputs[0]->GetBufferedRegion(), outputs[1]->GetBufferedRegion());
  ITK_TEST_EXPECT_TRUE(std::equal(outputs[0]->GetBufferPointer(),
                                  outputs[0]->GetBufferPointer() + outputs[0]->GetBufferedRegion().GetNumberOfPixels(),
                                  outputs[1]->GetBufferPointer()));
  return EXIT_SUCCESS;
}
} // namespace

int
rtkrayboxintersectioncompcudatest(int, char *[])
{
  // Cone-beam geometry with a flat detector, offsets and tilts.
  auto geometry = GeometryType::New();
  for (unsigned int i = 0; i < 8; i++)
    geometry->AddProjection(
      600. + 10. * i, 1100. - 15. * i, 47. * i, 3.5 * i - 7., 2. - i, 5. * i - 20., 3. * i, 1.5 * i, -0.75 * i);

  // A geometry without offsets, where column 32 has rays parallel to the faces of an axis-aligned
  // box, so that their direction has a zero component.
  auto centered = GeometryType::New();
  for (unsigned int i = 0; i < 4; i++)
    centered->AddProjection(700., 1000., 90. * i);

  // An axis-aligned box, and the box of a rotated volume, with a density.
  const auto alignedBox = [](CPUFilterType * filter) {
    filter->SetBoxMin(itk::MakePoint(-50., -40., -30.));
    filter->SetBoxMax(itk::MakePoint(45., 35., 25.));
  };
  auto volume = itk::Image<float, 3>::New();
  volume->SetRegions(itk::MakeSize(40, 30, 20));
  volume->SetOrigin(itk::MakePoint(-35., 20., -15.));
  volume->SetSpacing(itk::MakeVector(1.5, 2., 2.5));
  itk::Matrix<double, 3, 3> direction;
  const double              c = std::cos(0.3), s = std::sin(0.3);
  direction[0][0] = c;
  direction[0][1] = -s;
  direction[0][2] = 0.;
  direction[1][0] = s * std::cos(0.7);
  direction[1][1] = c * std::cos(0.7);
  direction[1][2] = -std::sin(0.7);
  direction[2][0] = s * std::sin(0.7);
  direction[2][1] = c * std::sin(0.7);
  direction[2][2] = std::cos(0.7);
  volume->SetDirection(direction);
  const auto rotatedBox = [&volume](CPUFilterType * filter) {
    filter->SetBoxFromImage(volume);
    filter->SetDensity(2.5);
  };

  std::cout << "\n\n****** Boxes in cone-beam geometries ******" << std::endl;
  ITK_TEST_EXPECT_TRUE(Compare(geometry, alignedBox) == EXIT_SUCCESS);
  ITK_TEST_EXPECT_TRUE(Compare(geometry, rotatedBox) == EXIT_SUCCESS);
  ITK_TEST_EXPECT_TRUE(Compare(centered, alignedBox) == EXIT_SUCCESS);
  ITK_TEST_EXPECT_TRUE(Compare(centered, rotatedBox) == EXIT_SUCCESS);

  std::cout << "\n\n****** Streaming along rows and projections, and in place ******" << std::endl;
  for (int streamingDirection : { 1, 2 })
    ITK_TEST_EXPECT_TRUE(Compare(geometry, rotatedBox, streamingDirection) == EXIT_SUCCESS);
  ITK_TEST_EXPECT_TRUE(Compare(geometry, rotatedBox, -1, true) == EXIT_SUCCESS);

  std::cout << "\n\n****** Geometries and settings computed on the CPU ******" << std::endl;
  auto parallel = GeometryType::New();
  for (unsigned int i = 0; i < 4; i++)
    parallel->AddProjection(700., 0., 45. * i);
  ITK_TEST_EXPECT_TRUE(Compare(parallel, rotatedBox) == EXIT_SUCCESS);
  auto cylindrical = GeometryType::New();
  for (unsigned int i = 0; i < 4; i++)
    cylindrical->AddProjection(700., 1000., 45. * i);
  cylindrical->SetRadiusCylindricalDetector(1000.);
  ITK_TEST_EXPECT_TRUE(Compare(cylindrical, rotatedBox) == EXIT_SUCCESS);
  const auto clippedBox = [&rotatedBox](CPUFilterType * filter) {
    rotatedBox(filter);
    filter->AddClipPlane(itk::MakeVector(0.6, 0.8, 0.), 10.);
  };
  ITK_TEST_EXPECT_TRUE(Compare(geometry, clippedBox) == EXIT_SUCCESS);
  const auto attenuatedBox = [&rotatedBox](CPUFilterType * filter) {
    rotatedBox(filter);
    filter->SetAttenuation(0.01);
  };
  ITK_TEST_EXPECT_TRUE(Compare(geometry, attenuatedBox) == EXIT_SUCCESS);

  // If all succeed
  std::cout << "\n\nTest PASSED! " << std::endl;
  return EXIT_SUCCESS;
}
