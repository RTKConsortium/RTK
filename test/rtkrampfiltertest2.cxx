#include "rtkTestConfiguration.h"

#include "itkImageFileWriter.h"
#include "itkTestingMacros.h"

#ifdef USE_CUDA
#  include "rtkCudaFFTRampImageFilter.h"
#else
#  include "rtkFFTRampImageFilter.h"
#endif

/**
 * \file rtkrampfiltertest.cxx
 *
 * \brief Functional test for the ramp filter of the FDK reconstruction.
 *
 * \author Julien JOmier
 */

int
rtkrampfiltertest2(int, char *[])
{
  constexpr unsigned int Dimension = 3;
  using PixelType = float;
#ifdef USE_CUDA
  using ImageType = itk::CudaImage<PixelType, Dimension>;
  using RampFilterType = rtk::CudaFFTRampImageFilter;
#else
  using ImageType = itk::Image<PixelType, Dimension>;
  using RampFilterType = rtk::FFTRampImageFilter<ImageType, ImageType>;
#endif

  auto                  image = ImageType::New();
  ImageType::RegionType region;
  region.SetSize(itk::MakeSize(64, 64, 64));
  image->SetRegions(region);
  image->Allocate();
  image->FillBuffer(10);

  auto rampFilter = RampFilterType::New();
#ifdef USE_CUDA
  ITK_EXERCISE_BASIC_OBJECT_METHODS(rampFilter, CudaFFTRampImageFilter, CudaFFTProjectionsConvolutionImageFilter);
#else
  ITK_EXERCISE_BASIC_OBJECT_METHODS(rampFilter, FFTRampImageFilter, FFTProjectionsConvolutionImageFilter);
#endif
  rampFilter->SetInput(image);

  // Windows are disabled by default
  constexpr double cosineCutFrequency = 0.;
  rampFilter->SetCosineCutFrequency(cosineCutFrequency);
  ITK_TEST_SET_GET_VALUE(cosineCutFrequency, rampFilter->GetCosineCutFrequency());
  constexpr double hammingFrequency = 0.;
  rampFilter->SetHammingFrequency(hammingFrequency);
  ITK_TEST_SET_GET_VALUE(hammingFrequency, rampFilter->GetHammingFrequency());
  constexpr double ramLakCutFrequency = 0.;
  rampFilter->SetRamLakCutFrequency(ramLakCutFrequency);
  ITK_TEST_SET_GET_VALUE(ramLakCutFrequency, rampFilter->GetRamLakCutFrequency());
  constexpr double sheppLoganCutFrequency = 0.;
  rampFilter->SetSheppLoganCutFrequency(sheppLoganCutFrequency);
  ITK_TEST_SET_GET_VALUE(sheppLoganCutFrequency, rampFilter->GetSheppLoganCutFrequency());

  // Check the setter with a non-default value, then restore the default
  const int defaultGreatestPrimeFactor = rampFilter->GetGreatestPrimeFactor();
  const int greatestPrimeFactor = defaultGreatestPrimeFactor + 1;
  rampFilter->SetGreatestPrimeFactor(greatestPrimeFactor);
  ITK_TEST_SET_GET_VALUE(greatestPrimeFactor, rampFilter->GetGreatestPrimeFactor());
  rampFilter->SetGreatestPrimeFactor(defaultGreatestPrimeFactor);

  try
  {
    rampFilter->Update();
  }
  catch (itk::ExceptionObject & err)
  {
    std::cerr << err << std::endl;
    exit(EXIT_FAILURE);
  }


  // Check the results
  auto  index = itk::MakeIndex(3, 21, 26);
  float value = 0.132652;
  if (std::abs(rampFilter->GetOutput()->GetPixel(index) - value) > 0.000001)
  {
    std::cout << "Output value #0 should be " << value << " found " << rampFilter->GetOutput()->GetPixel(index)
              << " instead." << std::endl;
    return EXIT_FAILURE;
  }

  // Testing the HannCutFrequency
  rampFilter->SetHannCutFrequency(0.8);
  rampFilter->Update();
  value = 0.149724;
  if (std::abs(rampFilter->GetOutput()->GetPixel(index) - value) > 0.000001)
  {
    std::cout << "Output value #1 should be " << value << " found " << rampFilter->GetOutput()->GetPixel(index)
              << " instead." << std::endl;
    return EXIT_FAILURE;
  }

  // Testing the HanncutFrequencyY
  rampFilter->SetHannCutFrequencyY(0.1);
  rampFilter->Update();
  value = 0.150181;
  if (std::abs(rampFilter->GetOutput()->GetPixel(index) - value) > 0.000001)
  {
    std::cout << "Output value #2 should be " << value << " found " << rampFilter->GetOutput()->GetPixel(index)
              << " instead." << std::endl;
    return EXIT_FAILURE;
  }

  // A greatest prime factor of 0 disables the extra padding, which does not
  // change the padded size of this image
  rampFilter->SetGreatestPrimeFactor(0);
  rampFilter->Update();
  ITK_TEST_EXPECT_TRUE(std::abs(rampFilter->GetOutput()->GetPixel(index) - value) <= 0.000001);

  // A truncation correction extent of 1 pixel mirrors nothing
  rampFilter->SetTruncationCorrection(1. / 64.);
  rampFilter->Update();
  ITK_TEST_EXPECT_TRUE(std::abs(rampFilter->GetOutput()->GetPixel(index) - value) <= 0.000001);

  std::cout << "Test PASSED! " << std::endl;
  return EXIT_SUCCESS;
}
