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

#include "rtkCudaUtilities.hcu"
#include "rtkCudaRayBoxIntersectionImageFilter.hcu"

#include <cuda_runtime.h>
#include <cfloat>

namespace
{
struct BoxParameters
{
  double rotation[9];
  double min[3];
  double max[3];
  double density;
};

// The operations of the CPU filter, in the same order and with intrinsics that are rounded to
// nearest, so that the compiler does not fuse multiplications and additions and the results are
// identical to the CPU, which does not use fused multiply-adds.
__global__ void
kernel_ray_box_intersection(const float *        input,
                            float *              output,
                            IndexValueType3      regionIndex,
                            SizeValueType3       regionSize,
                            itk::OffsetValueType inputRowPitch,
                            itk::OffsetValueType inputSlicePitch,
                            itk::OffsetValueType outputRowPitch,
                            itk::OffsetValueType outputSlicePitch,
                            const double *       projections,
                            BoxParameters        box)
{
  const size_t numberOfPixels = regionSize.x * regionSize.y * regionSize.z;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t pixel = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; pixel < numberOfPixels;
       pixel += stride)
  {
    // Signed, so that adding them to a negative region index gives a negative index.
    const auto     i = static_cast<itk::IndexValueType>(pixel % regionSize.x);
    const auto     j = static_cast<itk::IndexValueType>((pixel / regionSize.x) % regionSize.y);
    const auto     k = static_cast<itk::IndexValueType>(pixel / (regionSize.x * regionSize.y));
    const double   index[3] = { static_cast<double>(regionIndex.x + i),
                                static_cast<double>(regionIndex.y + j),
                                static_cast<double>(regionIndex.z + k) };
    const double * matrix = projections + 18 * k;
    const double * source = matrix + 12;
    const double * rotatedSource = matrix + 15;

    // Pixel position, as in ProjectionsRegionConstIteratorRayBasedWithFlatPanel::NewPixel(), and
    // ray direction, as in ProjectionsRegionConstIteratorRayBased::GetDirection().
    double sourceToPixel[3];
    for (unsigned int r = 0; r < 3; r++)
    {
      double position = matrix[4 * r + 3];
      for (unsigned int c = 0; c < 3; c++)
        position = __dadd_rn(position, __dmul_rn(matrix[4 * r + c], index[c]));
      sourceToPixel[r] = __dsub_rn(position, source[r]);
    }
    double squaredNorm = 0.;
    for (unsigned int r = 0; r < 3; r++)
      squaredNorm = __dadd_rn(squaredNorm, __dmul_rn(sourceToPixel[r], sourceToPixel[r]));
    const double norm = __dsqrt_rn(squaredNorm);

    // Intersection with the box, as in BoxShape::IsIntersectedByRay().
    double direction[3];
    for (unsigned int r = 0; r < 3; r++)
    {
      direction[r] = 0.;
      for (unsigned int c = 0; c < 3; c++)
        direction[r] = __dadd_rn(direction[r], __dmul_rn(box.rotation[3 * r + c], __ddiv_rn(sourceToPixel[c], norm)));
    }
    double infDist = -DBL_MAX;
    double supDist = DBL_MAX;
    bool   intersected = true;
    for (unsigned int d = 0; d < 3 && intersected; d++)
    {
      if (direction[d] == 0. && (rotatedSource[d] < box.min[d] || rotatedSource[d] > box.max[d]))
      {
        intersected = false;
        break;
      }
      const double invRayDir = __ddiv_rn(1., direction[d]);
      double       t1 = __dmul_rn(__dsub_rn(box.min[d], rotatedSource[d]), invRayDir);
      double       t2 = __dmul_rn(__dsub_rn(box.max[d], rotatedSource[d]), invRayDir);
      if (t1 > t2)
      {
        const double t = t1;
        t1 = t2;
        t2 = t;
      }
      infDist = (t1 < infDist) ? infDist : t1; // std::max(t1, infDist)
      supDist = (supDist < t2) ? supDist : t2; // std::min(t2, supDist)
      if (infDist > supDist || supDist < 0.)
        intersected = false;
    }

    const float value = input[i + j * inputRowPitch + k * inputSlicePitch];
    output[i + j * outputRowPitch + k * outputSlicePitch] =
      intersected ? __double2float_rn(__dadd_rn(value, __dmul_rn(box.density, __dsub_rn(supDist, infDist)))) : value;
  }
}
} // namespace

void
CUDA_ray_box_intersection(const float *              input,
                          float *                    output,
                          const itk::IndexValueType  regionIndex[3],
                          const itk::SizeValueType   regionSize[3],
                          const itk::OffsetValueType inputPitch[2],
                          const itk::OffsetValueType outputPitch[2],
                          const double *             projections,
                          const double               rotation[9],
                          const double               boxMin[3],
                          const double               boxMax[3],
                          double                     density)
{
  BoxParameters box;
  for (unsigned int i = 0; i < 9; i++)
    box.rotation[i] = rotation[i];
  for (unsigned int i = 0; i < 3; i++)
  {
    box.min[i] = boxMin[i];
    box.max[i] = boxMax[i];
  }
  box.density = density;

  const size_t projectionsSize = 18 * regionSize[2] * sizeof(double);
  double *     deviceProjections = nullptr;
  cudaMalloc(&deviceProjections, projectionsSize);
  CUDA_CHECK_ERROR;
  cudaMemcpy(deviceProjections, projections, projectionsSize, cudaMemcpyHostToDevice);
  CUDA_CHECK_ERROR;

  // Grid capped to a valid size on every device, covering the region with a grid-stride loop.
  constexpr unsigned int threadsPerBlock = 256;
  const size_t           numberOfPixels = regionSize[0] * regionSize[1] * regionSize[2];
  const size_t           blocks = (numberOfPixels + threadsPerBlock - 1) / threadsPerBlock;
  kernel_ray_box_intersection<<<static_cast<unsigned int>(blocks < 65535 ? blocks : 65535), threadsPerBlock>>>(
    input,
    output,
    make_longlong3(regionIndex[0], regionIndex[1], regionIndex[2]),
    make_ulonglong3(regionSize[0], regionSize[1], regionSize[2]),
    inputPitch[0],
    inputPitch[1],
    outputPitch[0],
    outputPitch[1],
    deviceProjections,
    box);
  CUDA_CHECK_ERROR;

  cudaFree(deviceProjections);
  CUDA_CHECK_ERROR;
}
