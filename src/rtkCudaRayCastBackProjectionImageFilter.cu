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

/*****************
 *  rtk #includes *
 *****************/
#include "rtkCudaUtilities.hcu"
#include "rtkConfiguration.h"
#include "rtkCudaIntersectBox.hcu"
#include "rtkCudaRayCastBackProjectionImageFilter.hcu"

/*****************
 *  C   #includes *
 *****************/
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

/*****************
 * CUDA #includes *
 *****************/
#include <cuda.h>

// TEXTURES AND CONSTANTS //

__constant__ int3   c_projSize;
__constant__ float3 c_boxMin;
__constant__ float3 c_boxMax;
__constant__ float3 c_spacing;
__constant__ int3   c_volSize;
__constant__ float  c_tStep;
__constant__ float  c_radius;
__constant__ float
  c_translatedProjectionIndexTransformMatrices[SLAB_SIZE * 12]; // Can process stacks of at most SLAB_SIZE projections
__constant__ float
  c_translatedVolumeTransformMatrices[SLAB_SIZE * 12]; // Can process stacks of at most SLAB_SIZE projections
__constant__ float c_sourcePos[SLAB_SIZE * 3];         // Can process stacks of at most SLAB_SIZE projections

template <unsigned int VVectorLength>
__global__ void
kernel_ray_cast_back_project(float * dev_vol_out, const float * dev_proj)
{
  itk::SizeValueType i = blockIdx.x * blockDim.x + threadIdx.x;
  itk::SizeValueType j = blockIdx.y * blockDim.y + threadIdx.y;
  itk::SizeValueType numThread = j * c_projSize.x + i;
  itk::SizeValueType proj = blockIdx.z * blockDim.z + threadIdx.z;

  if (i >= c_projSize.x || j >= c_projSize.y || proj >= c_projSize.z)
    return;

  // Declare variables used in the loop
  Ray    ray;
  float3 pixelPos;
  float  tnear, tfar;

  // Setting ray origin
  ray.o = make_float3(c_sourcePos[3 * proj], c_sourcePos[3 * proj + 1], c_sourcePos[3 * proj + 2]);

  if (c_radius == 0)
  {
    pixelPos = matrix_multiply(make_float3(i, j, 0), &(c_translatedProjectionIndexTransformMatrices[12 * proj]));
  }
  else
  {
    float3 posProj;
    posProj = matrix_multiply(make_float3(i, j, 0), &(c_translatedProjectionIndexTransformMatrices[12 * proj]));
    double a = posProj.x / c_radius;
    posProj.x = sin(a) * c_radius;
    posProj.z += (1. - cos(a)) * c_radius;
    pixelPos = matrix_multiply(posProj, &(c_translatedVolumeTransformMatrices[12 * proj]));
  }

  ray.d = pixelPos - ray.o;

  // Detect intersection with box
  if (intersectBox(ray, &tnear, &tfar, c_boxMin, c_boxMax) && tfar > 0.f && tnear < 1.0f && tfar != tnear)
  {
    tnear = fmaxf(tnear, 0.0f);
    tfar = fminf(tfar, 1.0f);

    // Step length in mm
    float3 dirInMM = c_spacing * ray.d;
    float  dirLengthInMM = sqrtf(dot(dirInMM, dirInMM));
    float  vStep = min(c_tStep / dirLengthInMM, tfar - tnear);
    float  mmStep = vStep * dirLengthInMM;

    // Skip rays intersecting less half a step
    float              projValues[VVectorLength];
    float              toSplat[VVectorLength];
    itk::SizeValueType indices[8];
    float              weights[8];
    int3               floor_pos;

    const itk::SizeValueType projOffset = (numThread + proj * c_projSize.x * c_projSize.y) * VVectorLength;
    for (unsigned int c = 0; c < VVectorLength; c++)
    {
      projValues[c] = dev_proj[projOffset + c];
      toSplat[c] = projValues[c] * mmStep;
    }

    // First position in the box
    float halfVStep = 0.5f * vStep;
    tnear = tnear + halfVStep;

    float3 pos = ray.o + tnear * ray.d;
    float3 step = vStep * ray.d;
    float  t;
    for (t = tnear; t <= tfar; t += vStep)
    {
      floor_pos.x = floorf(pos.x);
      floor_pos.y = floorf(pos.y);
      floor_pos.z = floorf(pos.z);

      // Compute the weights
      float3 Distance;
      Distance.x = pos.x - floor_pos.x;
      Distance.y = pos.y - floor_pos.y;
      Distance.z = pos.z - floor_pos.z;

      weights[0] = (1 - Distance.x) * (1 - Distance.y) * (1 - Distance.z); // weight000
      weights[1] = (1 - Distance.x) * (1 - Distance.y) * Distance.z;       // weight001
      weights[2] = (1 - Distance.x) * Distance.y * (1 - Distance.z);       // weight010
      weights[3] = (1 - Distance.x) * Distance.y * Distance.z;             // weight011
      weights[4] = Distance.x * (1 - Distance.y) * (1 - Distance.z);       // weight100
      weights[5] = Distance.x * (1 - Distance.y) * Distance.z;             // weight101
      weights[6] = Distance.x * Distance.y * (1 - Distance.z);             // weight110
      weights[7] = Distance.x * Distance.y * Distance.z;                   // weight111

      // Compute positions of sampling, taking into account the clamping
      int3 pos_low;
      pos_low.x = max(floor_pos.x, 0);
      pos_low.y = max(floor_pos.y, 0);
      pos_low.z = max(floor_pos.z, 0);

      int3 pos_high;
      pos_high.x = min(floor_pos.x + 1, c_volSize.x - 1);
      pos_high.y = min(floor_pos.y + 1, c_volSize.y - 1);
      pos_high.z = min(floor_pos.z + 1, c_volSize.z - 1);

      // Compute indices in the volume (using 64-bit arithmetic to avoid overflow on large volumes)
      const itk::SizeValueType volSize_X = c_volSize.x;
      const itk::SizeValueType volSize_XY = volSize_X * c_volSize.y;
      const itk::SizeValueType pxl = pos_low.x;
      const itk::SizeValueType pxh = pos_high.x;
      const itk::SizeValueType pyl = pos_low.y;
      const itk::SizeValueType pyh = pos_high.y;
      const itk::SizeValueType pzl = pos_low.z;
      const itk::SizeValueType pzh = pos_high.z;
      indices[0] = (pxl + pyl * volSize_X + pzl * volSize_XY) * VVectorLength; // index000
      indices[1] = (pxl + pyl * volSize_X + pzh * volSize_XY) * VVectorLength; // index001
      indices[2] = (pxl + pyh * volSize_X + pzl * volSize_XY) * VVectorLength; // index010
      indices[3] = (pxl + pyh * volSize_X + pzh * volSize_XY) * VVectorLength; // index011
      indices[4] = (pxh + pyl * volSize_X + pzl * volSize_XY) * VVectorLength; // index100
      indices[5] = (pxh + pyl * volSize_X + pzh * volSize_XY) * VVectorLength; // index101
      indices[6] = (pxh + pyh * volSize_X + pzl * volSize_XY) * VVectorLength; // index110
      indices[7] = (pxh + pyh * volSize_X + pzh * volSize_XY) * VVectorLength; // index111

      // Splat each component into the 8 neighbor voxels
      for (unsigned int c = 0; c < VVectorLength; c++)
      {
        atomicAdd(&dev_vol_out[indices[0] + c], toSplat[c] * weights[0]);
        atomicAdd(&dev_vol_out[indices[1] + c], toSplat[c] * weights[1]);
        atomicAdd(&dev_vol_out[indices[2] + c], toSplat[c] * weights[2]);
        atomicAdd(&dev_vol_out[indices[3] + c], toSplat[c] * weights[3]);
        atomicAdd(&dev_vol_out[indices[4] + c], toSplat[c] * weights[4]);
        atomicAdd(&dev_vol_out[indices[5] + c], toSplat[c] * weights[5]);
        atomicAdd(&dev_vol_out[indices[6] + c], toSplat[c] * weights[6]);
        atomicAdd(&dev_vol_out[indices[7] + c], toSplat[c] * weights[7]);
      }

      // Move to next position
      pos += step;
    }

    // Last position
    for (unsigned int c = 0; c < VVectorLength; c++)
    {
      const float lastToSplat = projValues[c] * (tfar - t + halfVStep) * dirLengthInMM;
      atomicAdd(&dev_vol_out[indices[0] + c], lastToSplat * weights[0]);
      atomicAdd(&dev_vol_out[indices[1] + c], lastToSplat * weights[1]);
      atomicAdd(&dev_vol_out[indices[2] + c], lastToSplat * weights[2]);
      atomicAdd(&dev_vol_out[indices[3] + c], lastToSplat * weights[3]);
      atomicAdd(&dev_vol_out[indices[4] + c], lastToSplat * weights[4]);
      atomicAdd(&dev_vol_out[indices[5] + c], lastToSplat * weights[5]);
      atomicAdd(&dev_vol_out[indices[6] + c], lastToSplat * weights[6]);
      atomicAdd(&dev_vol_out[indices[7] + c], lastToSplat * weights[7]);
    }
  }
}

void
CUDA_ray_cast_back_project(int                projSize[3],
                           int                volSize[3],
                           float *            translatedProjectionIndexTransformMatrices,
                           float *            translatedVolumeTransformMatrices,
                           const float *      dev_vol_in,
                           float *            dev_vol_out,
                           const float *      dev_proj,
                           float              t_step,
                           float *            source_positions,
                           float              radiusCylindricalDetector,
                           float              box_min[3],
                           float              box_max[3],
                           float              spacing[3],
                           const unsigned int vectorLength)
{
  // Constant memory
  cudaMemcpyToSymbol(c_projSize, projSize, sizeof(int3));
  cudaMemcpyToSymbol(c_boxMin, box_min, sizeof(float3));
  cudaMemcpyToSymbol(c_boxMax, box_max, sizeof(float3));
  cudaMemcpyToSymbol(c_spacing, spacing, sizeof(float3));
  cudaMemcpyToSymbol(c_volSize, volSize, sizeof(int3));
  cudaMemcpyToSymbol(c_tStep, &t_step, sizeof(float));
  cudaMemcpyToSymbol(c_radius, &radiusCylindricalDetector, sizeof(float));

  // Copy the source position matrix into a float3 in constant memory
  cudaMemcpyToSymbol(c_sourcePos, &(source_positions[0]), 3 * sizeof(float) * projSize[2]);

  // Copy the projection matrices into constant memory
  cudaMemcpyToSymbol(c_translatedProjectionIndexTransformMatrices,
                     &(translatedProjectionIndexTransformMatrices[0]),
                     12 * sizeof(float) * projSize[2]);
  cudaMemcpyToSymbol(
    c_translatedVolumeTransformMatrices, &(translatedVolumeTransformMatrices[0]), 12 * sizeof(float) * projSize[2]);

  // If not in place, input must be copied to output
  if (dev_vol_in != dev_vol_out)
  {
    size_t volMemSize = sizeof(float) * static_cast<size_t>(volSize[0]) * volSize[1] * volSize[2] * vectorLength;
    cudaMemcpy(dev_vol_out, dev_vol_in, volMemSize, cudaMemcpyDeviceToDevice);
    CUDA_CHECK_ERROR;
  }

  // Calling kernels
  dim3 dimBlock = dim3(8, 8, 4);
  dim3 dimGrid =
    dim3(iDivUp(projSize[0], dimBlock.x), iDivUp(projSize[1], dimBlock.y), iDivUp(projSize[2], dimBlock.z));

  switch (vectorLength)
  {
    case 1:
      kernel_ray_cast_back_project<1><<<dimGrid, dimBlock>>>(dev_vol_out, dev_proj);
      break;
    case 2:
      kernel_ray_cast_back_project<2><<<dimGrid, dimBlock>>>(dev_vol_out, dev_proj);
      break;
    case 3:
      kernel_ray_cast_back_project<3><<<dimGrid, dimBlock>>>(dev_vol_out, dev_proj);
      break;
    case 4:
      kernel_ray_cast_back_project<4><<<dimGrid, dimBlock>>>(dev_vol_out, dev_proj);
      break;
    case 5:
      kernel_ray_cast_back_project<5><<<dimGrid, dimBlock>>>(dev_vol_out, dev_proj);
      break;
    case 9:
      kernel_ray_cast_back_project<9><<<dimGrid, dimBlock>>>(dev_vol_out, dev_proj);
      break;
    case 16:
      kernel_ray_cast_back_project<16><<<dimGrid, dimBlock>>>(dev_vol_out, dev_proj);
      break;
    case 25:
      kernel_ray_cast_back_project<25><<<dimGrid, dimBlock>>>(dev_vol_out, dev_proj);
      break;
    default:
    {
      itkGenericExceptionMacro("Vector length " << vectorLength << " is not supported.");
    }
  }

  cudaDeviceSynchronize();
  CUDA_CHECK_ERROR;
}
