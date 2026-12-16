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

#ifndef rtkSumOfSquaresImageFilter_hxx
#define rtkSumOfSquaresImageFilter_hxx

#include <itkImageRegionConstIterator.h>
#include <itkImageRegionIterator.h>

namespace rtk
{

template <class TOutputImage>
SumOfSquaresImageFilter<TOutputImage>::SumOfSquaresImageFilter()
{
  m_SumOfSquares = 0;
}

template <class TOutputImage>
void
SumOfSquaresImageFilter<TOutputImage>::BeforeThreadedGenerateData()
{
  m_SumOfSquares = 0;
}

template <class TOutputImage>
void
SumOfSquaresImageFilter<TOutputImage>::DynamicThreadedGenerateData(const OutputImageRegionType & outputRegionForThread)
{
  itk::ImageRegionConstIterator<TOutputImage> inIt(this->GetInput(), outputRegionForThread);
  itk::ImageRegionIterator<TOutputImage>      outIt(this->GetOutput(), outputRegionForThread);

  OutputInternalPixelType sumOfSquares = 0;
  while (!outIt.IsAtEnd())
  {
    sumOfSquares += inIt.Get() * inIt.Get();

    // Pass the first input through unmodified
    outIt.Set(inIt.Get());

    // Move iterators
    ++inIt;
    ++outIt;
  }

  const std::lock_guard<std::mutex> lock(m_Mutex);
  m_SumOfSquares += sumOfSquares;
}

} // end namespace rtk

#endif
