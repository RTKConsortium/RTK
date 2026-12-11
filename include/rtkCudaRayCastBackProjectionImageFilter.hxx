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

#ifndef rtkCudaRayCastBackProjectionImageFilter_hxx
#define rtkCudaRayCastBackProjectionImageFilter_hxx

#include "rtkConfiguration.h"
// Conditional definition of the class to pass ITKHeaderTest
#ifdef RTK_USE_CUDA

#  include "rtkCudaRayCastBackProjectionImageFilter.h"
#  include "rtkCudaRayCastBackProjectionImageFilter.hcu"
#  include "rtkCudaUtilities.hcu"

#  include <itkImageRegionConstIterator.h>
#  include <itkImageRegionIteratorWithIndex.h>
#  include <itkLinearInterpolateImageFunction.h>
#  include <itkMacro.h>
#  include <itkNumericTraits.h>
#  include <itkPixelTraits.h>

namespace rtk
{

template <class TInputImage, class TOutputImage>
void
CudaRayCastBackProjectionImageFilter<TInputImage, TOutputImage>::GPUGenerateData()
{
  if (!this->GetGeometry()->GetSourceToDetectorDistances().empty() &&
      this->GetGeometry()->GetSourceToDetectorDistances()[0] == 0)
  {
    itkGenericExceptionMacro(<< "Parallel geometry is not handled by CUDA ray cast back projector.");
  }

  const auto * geometry = dynamic_cast<const GeometryType *>(this->GetGeometry());
  if (!geometry)
  {
    itkGenericExceptionMacro(<< "Error, ThreeDCircularProjectionGeometry expected");
  }
  constexpr unsigned int   Dimension = TInputImage::ImageDimension;
  const unsigned int       iFirstProj = this->GetInput(1)->GetRequestedRegion().GetIndex(Dimension - 1);
  const unsigned int       nProj = this->GetInput(1)->GetRequestedRegion().GetSize(Dimension - 1);
  const itk::SizeValueType nPixelsPerProj = this->GetInput(1)->GetBufferedRegion().GetSize(0) *
                                            this->GetInput(1)->GetBufferedRegion().GetSize(1) *
                                            itk::NumericTraits<typename TInputImage::PixelType>::GetLength();

  itk::Vector<double, 4> source_position;

  // Setting BoxMin and BoxMax
  float boxMin[3];
  float boxMax[3];
  for (unsigned int i = 0; i < 3; i++)
  {
    boxMin[i] = this->GetInput(0)->GetBufferedRegion().GetIndex()[i];
    boxMax[i] = boxMin[i] + this->GetInput(0)->GetBufferedRegion().GetSize()[i] - 1;
  }

  // Getting Spacing
  float spacing[3];
  for (unsigned int i = 0; i < 3; i++)
  {
    spacing[i] = this->GetInput(0)->GetSpacing()[i];
  }

  // Determine step size: if user provided a positive StepSize, use it. Otherwise use min(volume spacing)
  if (m_StepSize == 0.)
  {
    m_StepSize = *std::min_element(spacing, spacing + 3);
  }

  // Cuda convenient format for dimensions
  int projectionSize[3];
  projectionSize[0] = this->GetInput(1)->GetBufferedRegion().GetSize()[0];
  projectionSize[1] = this->GetInput(1)->GetBufferedRegion().GetSize()[1];

  int volumeSize[3];
  volumeSize[0] = this->GetOutput()->GetRequestedRegion().GetSize()[0];
  volumeSize[1] = this->GetOutput()->GetRequestedRegion().GetSize()[1];
  volumeSize[2] = this->GetOutput()->GetRequestedRegion().GetSize()[2];

  const float * pin = static_cast<const float *>(this->GetInput(0)->GetCudaDataManager()->GetConstGPUBufferPointer());
  float *       pout = static_cast<float *>(this->GetOutput()->GetCudaDataManager()->GetGPUBufferPointer());
  const float * pproj = static_cast<const float *>(this->GetInput(1)->GetCudaDataManager()->GetConstGPUBufferPointer());

  // Account for system rotations
  GeometryType::ThreeDHomogeneousMatrixType volPPToIndex;
  volPPToIndex = GetPhysicalPointToIndexMatrix(this->GetInput(0));

  // Compute matrix to translate the pixel indices on the volume and the detector
  // if the Requested region has non-zero index
  GeometryType::ThreeDHomogeneousMatrixType projIndexTranslation, volIndexTranslation;
  projIndexTranslation.SetIdentity();
  volIndexTranslation.SetIdentity();
  for (unsigned int i = 0; i < 3; i++)
  {
    projIndexTranslation[i][3] = this->GetInput(1)->GetBufferedRegion().GetIndex(i);
    volIndexTranslation[i][3] = -this->GetInput(0)->GetBufferedRegion().GetIndex(i);
  }

  // Compute matrices to transform projection index to volume index, one per projection
  auto * translatedProjectionIndexTransformMatrices = new float[12 * nProj];
  auto * translatedVolumeTransformMatrices = new float[12 * nProj];
  auto * source_positions = new float[4 * nProj];

  float radiusCylindricalDetector = geometry->GetRadiusCylindricalDetector();

  // Go over each projection
  for (unsigned int iProj = iFirstProj; iProj < iFirstProj + nProj; iProj++)
  {
    GeometryType::ThreeDHomogeneousMatrixType translatedProjectionIndexTransformMatrix;

    // The matrices required depend on the type of detector
    if (radiusCylindricalDetector == 0)
    {
      translatedProjectionIndexTransformMatrix =
        volIndexTranslation.GetVnlMatrix() * volPPToIndex.GetVnlMatrix() *
        geometry->GetProjectionCoordinatesToFixedSystemMatrix(iProj).GetVnlMatrix() *
        GetIndexToPhysicalPointMatrix(this->GetInput(1)).GetVnlMatrix() * projIndexTranslation.GetVnlMatrix();
      for (int j = 0; j < 3; j++) // Ignore the 4th row
        for (int k = 0; k < 4; k++)
          translatedProjectionIndexTransformMatrices[(j + 3 * (iProj - iFirstProj)) * 4 + k] =
            static_cast<float>(translatedProjectionIndexTransformMatrix[j][k]);
    }
    else
    {
      translatedProjectionIndexTransformMatrix =
        geometry->GetProjectionCoordinatesToDetectorSystemMatrix(iProj).GetVnlMatrix() *
        GetIndexToPhysicalPointMatrix(this->GetInput(1)).GetVnlMatrix() * projIndexTranslation.GetVnlMatrix();
      for (int j = 0; j < 3; j++) // Ignore the 4th row
        for (int k = 0; k < 4; k++)
          translatedProjectionIndexTransformMatrices[(j + 3 * (iProj - iFirstProj)) * 4 + k] =
            static_cast<float>(translatedProjectionIndexTransformMatrix[j][k]);

      GeometryType::ThreeDHomogeneousMatrixType translatedVolumeTransformMatrix =
        volIndexTranslation.GetVnlMatrix() * volPPToIndex.GetVnlMatrix() *
        geometry->GetRotationMatrices()[iProj].GetInverse();
      for (int j = 0; j < 3; j++) // Ignore the 4th row
        for (int k = 0; k < 4; k++)
          translatedVolumeTransformMatrices[(j + 3 * (iProj - iFirstProj)) * 4 + k] =
            static_cast<float>(translatedVolumeTransformMatrix[j][k]);
    }

    // Compute source position in volume indices
    source_position = volPPToIndex * geometry->GetSourcePosition(iProj);

    // Copy it into a single large array
    for (unsigned int d = 0; d < 3; d++)
      source_positions[(iProj - iFirstProj) * 3 + d] = source_position[d]; // Ignore the 4th component
  }

  itk::OffsetValueType projectionOffset = 0;
  const unsigned int   vectorLength = itk::PixelTraits<typename TInputImage::PixelType>::Dimension;

  for (unsigned int i = 0; i < nProj; i += SLAB_SIZE)
  {
    // If nProj is not a multiple of SLAB_SIZE, the last slab will contain less than SLAB_SIZE projections
    projectionSize[2] = std::min(nProj - i, static_cast<unsigned int>(SLAB_SIZE));
    projectionOffset = iFirstProj + i - this->GetInput(1)->GetBufferedRegion().GetIndex(2);

    CUDA_ray_cast_back_project(projectionSize,
                               volumeSize,
                               (&(translatedProjectionIndexTransformMatrices[12 * i])),
                               (&(translatedVolumeTransformMatrices[12 * i])),
                               pin,
                               pout,
                               pproj + nPixelsPerProj * projectionOffset,
                               m_StepSize,
                               (&(source_positions[3 * i])),
                               radiusCylindricalDetector,
                               boxMin,
                               boxMax,
                               spacing,
                               vectorLength);

    // Re-use the output as input
    pin = pout;
  }

  delete[] translatedProjectionIndexTransformMatrices;
  delete[] translatedVolumeTransformMatrices;
  delete[] source_positions;
}

} // end namespace rtk

#endif // end conditional definition of the class

#endif
