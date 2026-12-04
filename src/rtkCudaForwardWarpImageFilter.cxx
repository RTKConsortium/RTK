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

#include "rtkCudaForwardWarpImageFilter.h"
#include "rtkCudaForwardWarpImageFilter.hcu"
#include "rtkCudaUtilities.hcu"
#include "rtkHomogeneousMatrix.h"

#include <itkImageRegionConstIterator.h>
#include <itkImageRegionIteratorWithIndex.h>
#include <itkLinearInterpolateImageFunction.h>
#include <itkMacro.h>

namespace rtk
{

CudaForwardWarpImageFilter ::CudaForwardWarpImageFilter()
  : m_DVFTexture(itk::CudaTextureManager::New())
{}

void
CudaForwardWarpImageFilter ::GPUGenerateData()
{
  // Include non-zero index in matrix
  itk::Matrix<double, 4, 4> matrixIdxOutputVol;
  itk::Matrix<double, 4, 4> matrixIdxInputVol;
  itk::Matrix<double, 4, 4> indexInputToPPInputMatrix;
  itk::Matrix<double, 4, 4> indexInputToIndexDVFMatrix;
  itk::Matrix<double, 4, 4> PPOutputToIndexOutputMatrix;
  matrixIdxOutputVol.SetIdentity();
  matrixIdxInputVol.SetIdentity();
  for (unsigned int i = 0; i < 3; i++)
  {
    matrixIdxOutputVol[i][3] = this->GetOutput()->GetRequestedRegion().GetIndex()[i];
    matrixIdxInputVol[i][3] = this->GetInput(0)->GetBufferedRegion().GetIndex()[i];
  }

  // Cuda convenient format for dimensions
  itk::SizeValueType inputVolumeSize[3];
  inputVolumeSize[0] = this->GetInput(0)->GetBufferedRegion().GetSize()[0];
  inputVolumeSize[1] = this->GetInput(0)->GetBufferedRegion().GetSize()[1];
  inputVolumeSize[2] = this->GetInput(0)->GetBufferedRegion().GetSize()[2];

  itk::SizeValueType inputDVFSize[3];
  inputDVFSize[0] = this->GetDisplacementField()->GetBufferedRegion().GetSize()[0];
  inputDVFSize[1] = this->GetDisplacementField()->GetBufferedRegion().GetSize()[1];
  inputDVFSize[2] = this->GetDisplacementField()->GetBufferedRegion().GetSize()[2];

  itk::SizeValueType outputVolumeSize[3];
  outputVolumeSize[0] = this->GetOutput()->GetBufferedRegion().GetSize()[0];
  outputVolumeSize[1] = this->GetOutput()->GetBufferedRegion().GetSize()[1];
  outputVolumeSize[2] = this->GetOutput()->GetBufferedRegion().GetSize()[2];

  const float * pinVol =
    static_cast<const float *>(this->GetInput(0)->GetCudaDataManager()->GetConstGPUBufferPointer());
  float *       poutVol = static_cast<float *>(this->GetOutput()->GetCudaDataManager()->GetGPUBufferPointer());
  const float * pDVF =
    static_cast<const float *>(this->GetDisplacementField()->GetCudaDataManager()->GetConstGPUBufferPointer());

  // Transform matrices that we will need during the ForwardWarping process
  indexInputToPPInputMatrix =
    GetIndexToPhysicalPointMatrix(this->GetInput(0)).GetVnlMatrix() * matrixIdxInputVol.GetVnlMatrix();

  indexInputToIndexDVFMatrix = GetPhysicalPointToIndexMatrix(this->GetDisplacementField()).GetVnlMatrix() *
                               GetIndexToPhysicalPointMatrix(this->GetInput(0)).GetVnlMatrix() *
                               matrixIdxInputVol.GetVnlMatrix();

  PPOutputToIndexOutputMatrix = GetPhysicalPointToIndexMatrix(this->GetOutput()).GetVnlMatrix();

  // Convert the matrices to arrays of floats (skipping the last line, as we don't care)
  float fIndexInputToPPInputMatrix[12];
  float fIndexInputToIndexDVFMatrix[12];
  float fPPOutputToIndexOutputMatrix[12];
  for (int j = 0; j < 12; j++)
  {
    fIndexInputToIndexDVFMatrix[j] = static_cast<float>(indexInputToIndexDVFMatrix[j / 4][j % 4]);
    fPPOutputToIndexOutputMatrix[j] = static_cast<float>(PPOutputToIndexOutputMatrix[j / 4][j % 4]);
    fIndexInputToPPInputMatrix[j] = static_cast<float>(indexInputToPPInputMatrix[j / 4][j % 4]);
  }

  bool isLinear = false;
  if (std::string("LinearInterpolateImageFunction") == this->GetInterpolator()->GetNameOfClass())
    isLinear = true;
  else if (std::string("NearestNeighborInterpolateImageFunction") == this->GetInterpolator()->GetNameOfClass())
    isLinear = false;
  else
    itkGenericExceptionMacro(<< "In rtkCudaForwardWarpImageFilter: unknown interpolator");

  constexpr unsigned int dvfComponents = itk::PixelTraits<DVFType::PixelType>::Dimension;
  m_DVFTexture->Upload(itk::Size<3>{ { inputDVFSize[0], inputDVFSize[1], inputDVFSize[2] } }, pDVF, dvfComponents);
  const auto dvfTextures = m_DVFTexture->GetTextures<dvfComponents>();

  // Run on GPU
  CUDA_ForwardWarp(inputVolumeSize,
                   outputVolumeSize,
                   fIndexInputToPPInputMatrix,
                   fIndexInputToIndexDVFMatrix,
                   fPPOutputToIndexOutputMatrix,
                   pinVol,
                   dvfTextures.m_Handles,
                   poutVol,
                   isLinear);
}

} // end namespace rtk

template class itk::CudaImageToImageFilter<
  itk::CudaImage<float, 3>,
  itk::CudaImage<float, 3>,
  rtk::ForwardWarpImageFilter<itk::CudaImage<float, 3>,
                              itk::CudaImage<float, 3>,
                              itk::CudaImage<itk::CovariantVector<float, 3>, 3>>>;
