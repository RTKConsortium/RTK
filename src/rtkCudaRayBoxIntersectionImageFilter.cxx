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

#include "rtkCudaRayBoxIntersectionImageFilter.h"
#include "rtkCudaRayBoxIntersectionImageFilter.hcu"
#include "rtkHomogeneousMatrix.h"

#include <utility>
#include <vector>

namespace rtk
{

CudaRayBoxIntersectionImageFilter::CudaRayBoxIntersectionImageFilter() = default;

void
CudaRayBoxIntersectionImageFilter::GPUGenerateData()
{
  // The GPU computes the rays of rtk::ProjectionsRegionConstIteratorRayBasedWithFlatPanel, from
  // a point source to a flat detector, without attenuation or clip planes. Other cases use the
  // CPU.
  const ThreeDCircularProjectionGeometry * geometry = this->GetGeometry();
  if (geometry->GetSourceToDetectorDistances().empty() || geometry->GetSourceToDetectorDistances()[0] == 0. ||
      geometry->GetRadiusCylindricalDetector() != 0. || this->GetAttenuation() != 0. ||
      !this->GetPlaneDirections().empty())
  {
    CPUSuperclass::GenerateData();
    return;
  }

  const ImageType * input = this->GetInput();
  ImageType *       output = this->GetOutput();
  const auto &      region = output->GetRequestedRegion();
  if (region.GetNumberOfPixels() == 0)
    return;

  // The box is rotated by its transposed direction and its corners are sorted, as in
  // rtk::BoxShape::IsIntersectedByRay().
  RotationMatrixType rotation;
  rotation = this->GetDirection().GetTranspose();
  PointType boxMin = rotation * this->GetBoxMin();
  PointType boxMax = rotation * this->GetBoxMax();
  for (unsigned int i = 0; i < 3; i++)
    if (boxMin[i] > boxMax[i])
      std::swap(boxMin[i], boxMax[i]);

  // For each projection, the matrix from pixel index to position and the source position, as in
  // rtk::ProjectionsRegionConstIteratorRayBasedWithFlatPanel::NewProjection(), and the source
  // position rotated like the box.
  using MatrixType = itk::Matrix<double, 3, 4>;
  MatrixType postMatrix;
  postMatrix.SetIdentity();
  std::vector<double> projections;
  projections.reserve(18 * region.GetSize(2));
  for (unsigned int k = 0; k < region.GetSize(2); k++)
  {
    const auto      projection = static_cast<unsigned int>(region.GetIndex(2) + k);
    const auto      source = PointType(postMatrix * geometry->GetSourcePosition(projection));
    const PointType rotatedSource = rotation * source;
    MatrixType      matrix;
    matrix = postMatrix.GetVnlMatrix() *
             geometry->GetProjectionCoordinatesToFixedSystemMatrix(projection).GetVnlMatrix() *
             GetIndexToPhysicalPointMatrix(input).GetVnlMatrix();
    for (unsigned int i = 0; i < 3; i++)
      for (unsigned int j = 0; j < 4; j++)
        projections.push_back(matrix[i][j]);
    for (unsigned int i = 0; i < 3; i++)
      projections.push_back(source[i]);
    for (unsigned int i = 0; i < 3; i++)
      projections.push_back(rotatedSource[i]);
  }

  const auto * inputBuffer = static_cast<const float *>(input->GetCudaDataManager()->GetConstGPUBufferPointer()) +
                             input->ComputeOffset(region.GetIndex());
  auto * outputBuffer = static_cast<float *>(output->GetCudaDataManager()->GetGPUBufferPointer()) +
                        output->ComputeOffset(region.GetIndex());
  double rotationValues[9];
  for (unsigned int i = 0; i < 3; i++)
    for (unsigned int j = 0; j < 3; j++)
      rotationValues[3 * i + j] = rotation[i][j];
  const double minValues[3] = { boxMin[0], boxMin[1], boxMin[2] };
  const double maxValues[3] = { boxMax[0], boxMax[1], boxMax[2] };

  CUDA_ray_box_intersection(inputBuffer,
                            outputBuffer,
                            region.GetIndex().data(),
                            region.GetSize().data(),
                            input->GetOffsetTable() + 1,
                            output->GetOffsetTable() + 1,
                            projections.data(),
                            rotationValues,
                            minValues,
                            maxValues,
                            this->GetDensity());
}

} // end namespace rtk

template class itk::CudaInPlaceImageFilter<
  itk::CudaImage<float, 3>,
  itk::CudaImage<float, 3>,
  rtk::RayBoxIntersectionImageFilter<itk::CudaImage<float, 3>, itk::CudaImage<float, 3>>>;
