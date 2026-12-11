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

#ifndef rtkCudaRayBoxIntersectionImageFilter_h
#define rtkCudaRayBoxIntersectionImageFilter_h

#include "rtkConfiguration.h"
// Conditional definition of the class to pass ITKHeaderTest
#ifdef RTK_USE_CUDA

#  include "rtkRayBoxIntersectionImageFilter.h"
#  include "RTKExport.h"

#  include <itkCudaImage.h>
#  include <itkCudaInPlaceImageFilter.h>

#  include "rtkCudaExternTemplates.h"

#  ifdef RTK_EXTERN_TEMPLATES
ITK_GCC_PRAGMA_DIAG_PUSH()
ITK_GCC_PRAGMA_DIAG(ignored "-Wattributes")
extern template class RTK_EXPORT_EXPLICIT
  itk::CudaInPlaceImageFilter<itk::CudaImage<float, 3>,
                              itk::CudaImage<float, 3>,
                              rtk::RayBoxIntersectionImageFilter<itk::CudaImage<float, 3>, itk::CudaImage<float, 3>>>;
ITK_GCC_PRAGMA_DIAG_POP()
#  endif

namespace rtk
{

/** \class CudaRayBoxIntersectionImageFilter
 * \brief CUDA version of rtk::RayBoxIntersectionImageFilter.
 *
 * The intersection length of each ray with the box is computed on the GPU in double precision,
 * with the operations of rtk::RayBoxIntersectionImageFilter in the same order, so that the
 * output is identical. The GPU handles rays from a point source to a flat detector without
 * attenuation or clip planes, as in the normalization of iterative reconstructions. Other
 * geometries and settings use rtk::RayBoxIntersectionImageFilter on the CPU.
 *
 * \see rtk::RayBoxIntersectionImageFilter
 *
 * \test rtkrayboxintersectioncompcudatest.cxx
 *
 * \ingroup RTK CudaImageToImageFilter
 */
class RTK_EXPORT CudaRayBoxIntersectionImageFilter
  : public itk::CudaInPlaceImageFilter<
      itk::CudaImage<float, 3>,
      itk::CudaImage<float, 3>,
      RayBoxIntersectionImageFilter<itk::CudaImage<float, 3>, itk::CudaImage<float, 3>>>
{
public:
  ITK_DISALLOW_COPY_AND_MOVE(CudaRayBoxIntersectionImageFilter);

  /** Convenience type alias **/
  using ImageType = itk::CudaImage<float, 3>;
  using CPUSuperclass = RayBoxIntersectionImageFilter<ImageType, ImageType>;

  /** Standard class type alias. */
  using Self = CudaRayBoxIntersectionImageFilter;
  using Superclass = itk::CudaInPlaceImageFilter<ImageType, ImageType, CPUSuperclass>;
  using Pointer = itk::SmartPointer<Self>;
  using ConstPointer = itk::SmartPointer<const Self>;

  /** Method for creation through the object factory. */
  itkNewMacro(Self);

  /** Run-time type information (and related methods). */
  itkOverrideGetNameOfClassMacro(CudaRayBoxIntersectionImageFilter);

protected:
  CudaRayBoxIntersectionImageFilter();
  ~CudaRayBoxIntersectionImageFilter() override = default;

  void
  GPUGenerateData() override;
};

} // end namespace rtk

#endif // end conditional definition of the class

#endif
