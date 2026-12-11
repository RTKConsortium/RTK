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

#ifndef rtkCudaRayCastBackProjectionImageFilter_h
#define rtkCudaRayCastBackProjectionImageFilter_h

#include "rtkConfiguration.h"
// Conditional definition of the class to pass ITKHeaderTest
#ifdef RTK_USE_CUDA

#  include "rtkBackProjectionImageFilter.h"
#  include "RTKExport.h"

#  include <itkCudaImage.h>
#  include <itkCudaInPlaceImageFilter.h>
#  include "rtkThreeDCircularProjectionGeometry.h"

#  include "rtkCudaExternTemplates.h"

#  ifdef RTK_EXTERN_TEMPLATES
ITK_GCC_PRAGMA_DIAG_PUSH()
ITK_GCC_PRAGMA_DIAG(ignored "-Wattributes")
extern template class RTK_EXPORT_EXPLICIT
  itk::CudaInPlaceImageFilter<itk::CudaImage<float, 3>,
                              itk::CudaImage<float, 3>,
                              rtk::BackProjectionImageFilter<itk::CudaImage<float, 3>, itk::CudaImage<float, 3>>>;
ITK_GCC_PRAGMA_DIAG_POP()
#  endif

namespace rtk
{

/** \class CudaRayCastBackProjectionImageFilter
 * \brief Cuda version of the  backprojection.
 *
 * GPU-based implementation of the backprojection step of the
 * [Feldkamp, Davis, Kress, 1984] algorithm for filtered backprojection
 * reconstruction of cone-beam CT images with a circular source trajectory.
 *
 * \test rtksarttest.cxx
 *
 * \author Simon Rit
 *
 * \ingroup RTK Projector CudaImageToImageFilter
 */
template <class TInputImage = itk::CudaImage<float, 3>, class TOutputImage = TInputImage>
class ITK_TEMPLATE_EXPORT CudaRayCastBackProjectionImageFilter
  : public itk::CudaInPlaceImageFilter<TInputImage, TOutputImage, BackProjectionImageFilter<TInputImage, TOutputImage>>
{
public:
  ITK_DISALLOW_COPY_AND_MOVE(CudaRayCastBackProjectionImageFilter);

  /** Standard class type alias. */
  using ImageType = TInputImage;
  using BackProjectionImageFilterType = BackProjectionImageFilter<TInputImage, TOutputImage>;
  using Self = CudaRayCastBackProjectionImageFilter;
  using Superclass = itk::CudaInPlaceImageFilter<TInputImage, TOutputImage, BackProjectionImageFilterType>;
  using Pointer = itk::SmartPointer<Self>;
  using ConstPointer = itk::SmartPointer<const Self>;

  using OutputImageRegionType = typename TOutputImage::RegionType;
  using ProjectionImageType = itk::CudaImage<typename TInputImage::PixelType, TInputImage::ImageDimension - 1>;
  using ProjectionImagePointer = typename ProjectionImageType::Pointer;
  using GeometryType = rtk::ThreeDCircularProjectionGeometry;
  using GeometryPointer = GeometryType::Pointer;

  /** Method for creation through the object factory. */
  itkNewMacro(Self);

  /** Run-time type information (and related methods). */
  itkOverrideGetNameOfClassMacro(CudaRayCastBackProjectionImageFilter);

  /** Set step size along ray (in mm). Default is the min value of spacing. */
  itkGetConstMacro(StepSize, double);
  itkSetMacro(StepSize, double);

protected:
  CudaRayCastBackProjectionImageFilter() = default;
  ~CudaRayCastBackProjectionImageFilter() override = default;

  void
  GPUGenerateData() override;

private:
  double m_StepSize{ 0. };
};

} // end namespace rtk

#  ifndef ITK_MANUAL_INSTANTIATION
#    include "rtkCudaRayCastBackProjectionImageFilter.hxx"
#  endif

#endif // end conditional definition of the class

#endif
