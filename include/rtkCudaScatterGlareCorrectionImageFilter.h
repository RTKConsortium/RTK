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

#ifndef rtkCudaScatterGlareCorrectionImageFilter_h
#define rtkCudaScatterGlareCorrectionImageFilter_h

#include "rtkConfiguration.h"
// Conditional definition of the class to pass ITKHeaderTest
#ifdef RTK_USE_CUDA


#  include "rtkCudaFFTProjectionsConvolutionImageFilter.h"
#  include "rtkScatterGlareCorrectionImageFilter.h"
#  include "RTKExport.h"

#  include "rtkCudaExternTemplates.h"

#  ifdef RTK_EXTERN_TEMPLATES
ITK_GCC_PRAGMA_DIAG_PUSH()
ITK_GCC_PRAGMA_DIAG(ignored "-Wattributes")
extern template class RTK_EXPORT_EXPLICIT rtk::CudaFFTProjectionsConvolutionImageFilter<
  rtk::ScatterGlareCorrectionImageFilter<itk::CudaImage<float, 3>, itk::CudaImage<float, 3>, float>>;
ITK_GCC_PRAGMA_DIAG_POP()
#  endif

namespace rtk
{

/** \class CudaScatterGlareCorrectionImageFilter
 * \brief Implements the scatter glare correction
 *
 * Uses CUFFT for the projection fft and ifft.
 *
 * \test rtkscatterglarefiltertest.cxx
 *
 * \author Simon Rit
 *
 * \ingroup RTK CudaImageToImageFilter
 */
class RTK_EXPORT CudaScatterGlareCorrectionImageFilter
  : public CudaFFTProjectionsConvolutionImageFilter<
      ScatterGlareCorrectionImageFilter<itk::CudaImage<float, 3>, itk::CudaImage<float, 3>, float>>
{
public:
  ITK_DISALLOW_COPY_AND_MOVE(CudaScatterGlareCorrectionImageFilter);

  /** Standard class type alias. */
  using Self = CudaScatterGlareCorrectionImageFilter;
  using Superclass = CudaFFTProjectionsConvolutionImageFilter<
    ScatterGlareCorrectionImageFilter<itk::CudaImage<float, 3>, itk::CudaImage<float, 3>, float>>;
  using Pointer = itk::SmartPointer<Self>;
  using ConstPointer = itk::SmartPointer<const Self>;

  /** Standard New method. */
  itkNewMacro(Self);

  /** Runtime information support. */
  itkOverrideGetNameOfClassMacro(CudaScatterGlareCorrectionImageFilter);

protected:
  CudaScatterGlareCorrectionImageFilter() {}
  ~CudaScatterGlareCorrectionImageFilter() override = default;

}; // end of class

} // end namespace rtk

#endif // end conditional definition of the class

#endif
