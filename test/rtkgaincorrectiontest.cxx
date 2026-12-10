/*=========================================================================
 *
 *  Copyright RTK Consortium
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *         https://www.apache.org/licenses/LICENSE-2.0.txt
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 *=========================================================================*/

#include "rtkTest.h"
#include "rtkMacro.h"
#include "rtkTestConfiguration.h"

#include <cmath>
#include <itkImageRegionConstIterator.h>
#include <itkImageRegionIteratorWithIndex.h>
#include <itkMultiplyImageFilter.h>
#include <itkTestingMacros.h>

#ifdef USE_CUDA
#  include "rtkCudaPolynomialGainCorrectionImageFilter.h"
#else
#  include "rtkPolynomialGainCorrectionImageFilter.h"
#endif


/**
 * \file rtkgaincorrectiontest.cxx
 *
 * \brief Functional test for the polynomial gain correction filter
 *
 * \author Sebastien Brousmiche
 */

constexpr unsigned int Dimension = 3;
#ifdef USE_CUDA
using InputImageType = itk::CudaImage<unsigned short, Dimension>;
using OutputImageType = itk::CudaImage<float, Dimension>;
#else
using InputImageType = itk::Image<unsigned short, Dimension>;
using OutputImageType = itk::Image<float, Dimension>;
#endif

constexpr int modelOrder = 3;
constexpr int sizeI = 100;

InputImageType::Pointer
createDarkImage()
{
  auto size = itk::MakeSize(sizeI, sizeI, 1);
  auto spacing = itk::MakeVector(1.F, 1.F, 1.F);

  InputImageType::RegionType region;
  region.SetSize(size);

  auto darkImage = InputImageType::New();
  darkImage->SetRegions(region);
  darkImage->SetSpacing(spacing);
  darkImage->Allocate();
  darkImage->FillBuffer(0.0F);

  float orig_x = -static_cast<float>(size[0] - 1) / 2.F;
  float orig_y = -static_cast<float>(size[1] - 1) / 2.F;

  itk::ImageRegionIteratorWithIndex<InputImageType> itIn(darkImage, darkImage->GetLargestPossibleRegion());
  itIn.GoToBegin();
  while (!itIn.IsAtEnd())
  {
    InputImageType::IndexType idx = itIn.GetIndex();
    float                     xx = static_cast<float>(idx[0]) + orig_x;
    float                     yy = static_cast<float>(idx[1]) + orig_y;
    float                     rr = std::sqrt(xx * xx + yy * yy);
    itIn.Set(static_cast<unsigned short>(rr));
    ++itIn;
  }

  return darkImage;
}

OutputImageType::Pointer
createGainImage(int order = modelOrder)
{
  auto size = itk::MakeSize(sizeI, sizeI, order);
  auto spacing = itk::MakeVector(1.F, 1.F, 1.F);

  OutputImageType::RegionType region;
  region.SetSize(size);

  auto gainImage = OutputImageType::New();
  gainImage->SetRegions(region);
  gainImage->SetSpacing(spacing);
  gainImage->Allocate();
  gainImage->FillBuffer(0.0F);

  itk::ImageRegionIteratorWithIndex<OutputImageType> itIn(gainImage, gainImage->GetLargestPossibleRegion());
  itIn.GoToBegin();
  while (!itIn.IsAtEnd())
  {
    InputImageType::IndexType idx = itIn.GetIndex();
    float                     value = 0.F;
    if (idx[2] == 0)
      value = 1.2F;
    else if (idx[2] == 1)
      value = 0.016F;
    else if (idx[2] == 3)
      value = -0.003F;

    itIn.Set(value);
    ++itIn;
  }

  return gainImage;
}

InputImageType::Pointer
createInputImage()
{
  auto size = itk::MakeSize(sizeI, sizeI, 1);
  auto spacing = itk::MakeVector(1.F, 1.F, 1.F);

  InputImageType::RegionType region;
  region.SetSize(size);

  auto inputImage = InputImageType::New();
  inputImage->SetRegions(region);
  inputImage->SetSpacing(spacing);
  inputImage->Allocate();
  inputImage->FillBuffer(32000.0F);

  return inputImage;
}

OutputImageType::Pointer
generateExpectedOutput(const InputImageType *  inputImage,
                       float                   K,
                       const InputImageType *  darkImage,
                       const OutputImageType * gainImage)
{
  auto size = itk::MakeSize(sizeI, sizeI, 1);
  auto spacing = itk::MakeVector(1.F, 1.F, 1.F);

  OutputImageType::RegionType region;
  region.SetSize(size);

  auto expectedOutput = OutputImageType::New();
  expectedOutput->SetRegions(region);
  expectedOutput->SetSpacing(spacing);
  expectedOutput->Allocate();
  expectedOutput->FillBuffer(0.0F);

  itk::ImageRegionConstIterator<InputImageType> itIn(inputImage, inputImage->GetLargestPossibleRegion());
  itk::ImageRegionIterator<OutputImageType>     itOut(expectedOutput, expectedOutput->GetLargestPossibleRegion());

  InputImageType::RegionType darkRegion = inputImage->GetLargestPossibleRegion();
  darkRegion.SetSize(2, 1);
  darkRegion.SetIndex(2, 0);
  itk::ImageRegionConstIterator<InputImageType> itDark(darkImage, darkRegion);

  // Get gain map buffer
  const float * gainBuffer = gainImage->GetBufferPointer();
  const auto    order = static_cast<int>(gainImage->GetLargestPossibleRegion().GetSize(2));

  itIn.GoToBegin();
  itOut.GoToBegin();
  itDark.GoToBegin();

  float sizeI2 = sizeI * sizeI;
  for (int j = 0; j < sizeI; ++j)
  {
    for (int i = 0; i < sizeI; ++i)
    {
      int darkx = static_cast<int>(itDark.Get());
      int px = static_cast<int>(itIn.Get()) - darkx;
      px = (px >= 0) ? px : 0;

      float correctedValue = 0.F;
      auto  powValue = static_cast<float>(px);
      for (int m = 0; m < order; ++m)
      {
        int   gainidx = m * sizeI2 + j * sizeI + i;
        float Aij = gainBuffer[gainidx];
        correctedValue += Aij * powValue;
        powValue *= powValue;
      }
      correctedValue *= K;

      itOut.Set(correctedValue);

      ++itIn;
      ++itOut;
      ++itDark;
    }
  }

  return expectedOutput;
}


int
rtkgaincorrectiontest(int, char *[])
{
  const float K = 0.5F;
#ifdef USE_CUDA
  using GainCorrectionType = rtk::CudaPolynomialGainCorrectionImageFilter;
#else
  using GainCorrectionType = rtk::PolynomialGainCorrectionImageFilter<InputImageType, OutputImageType>;
#endif
  auto gainfilter = GainCorrectionType::New();
#ifdef USE_CUDA
  ITK_EXERCISE_BASIC_OBJECT_METHODS(gainfilter, CudaPolynomialGainCorrectionImageFilter, CudaImageToImageFilter);
#else
  ITK_EXERCISE_BASIC_OBJECT_METHODS(gainfilter, PolynomialGainCorrectionImageFilter, ImageToImageFilter);
#endif

  // Set filter inputs
  InputImageType::Pointer darkImage = createDarkImage();
  gainfilter->SetDarkImage(darkImage);

  OutputImageType::Pointer gainImage = createGainImage();
  gainfilter->SetGainCoefficients(gainImage);

  gainfilter->SetK(K);
  ITK_TEST_SET_GET_VALUE(K, gainfilter->GetK());

  InputImageType::Pointer testImage = createInputImage();
  gainfilter->SetInput(testImage);

  // Compare the output of the filter with the expected output
  auto checkOutput = [&]() {
    TRY_AND_EXIT_ON_ITK_EXCEPTION(gainfilter->Update())
    OutputImageType::Pointer outputImage = gainfilter->GetOutput();
    OutputImageType::Pointer expectedOutput =
      generateExpectedOutput(testImage, K, gainfilter->GetDarkImage(), gainfilter->GetGainCoefficients());

    itk::ImageRegionConstIterator<OutputImageType> itExp(expectedOutput, expectedOutput->GetLargestPossibleRegion());
    itk::ImageRegionConstIterator<OutputImageType> itOut(outputImage, outputImage->GetLargestPossibleRegion());

    itExp.GoToBegin();
    itOut.GoToBegin();
    float diffValue = 0.F;
    while (!itExp.IsAtEnd())
    {
      diffValue += std::abs(itExp.Get() - itOut.Get());
      ++itExp;
      ++itOut;
    }
    diffValue /= static_cast<float>(sizeI * sizeI);
    std::cout << diffValue << std::endl;
    if (!(diffValue < 1.F))
    {
      std::cerr << "Test Failed! " << std::endl;
      exit(EXIT_FAILURE);
    }
  };
  checkOutput();

  // The output must be updated when the dark image is changed
  darkImage = createDarkImage();
  darkImage->FillBuffer(0);
  gainfilter->SetDarkImage(darkImage);
  checkOutput();

  // The output must be updated when the connected dark image is modified
  darkImage->FillBuffer(100);
  darkImage->Modified();
  checkOutput();

  // The output must be updated when the connected gain coefficients are modified
  float * gainBuffer = gainImage->GetBufferPointer();
  for (size_t i = 0; i < gainImage->GetPixelContainer()->Size(); ++i)
    gainBuffer[i] *= 2.F;
  gainImage->Modified();
  checkOutput();

  // The output must be updated when the filter producing the gain coefficients
  // is modified
  using MultiplyType = itk::MultiplyImageFilter<OutputImageType, OutputImageType>;
  auto multiply = MultiplyType::New();
  multiply->SetInput(createGainImage());
  multiply->SetConstant(1.F);
  gainfilter->SetGainCoefficients(multiply->GetOutput());
  checkOutput();
  multiply->SetConstant(2.F);
  checkOutput();

  // The output must be updated when the polynomial order is changed
  multiply->SetInput(createGainImage(modelOrder - 1));
  checkOutput();
  gainImage = createGainImage(1);
  gainfilter->SetGainCoefficients(gainImage);
  checkOutput();

  std::cout << "\n\nTest PASSED! " << std::endl;

  return EXIT_SUCCESS;
}
