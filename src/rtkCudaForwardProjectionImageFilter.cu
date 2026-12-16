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
#include "rtkCudaForwardProjectionImageFilter.hcu"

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
#include <cuda_runtime.h>

// CONSTANTS //
__constant__ SizeValueType3 c_projSize;
__constant__ float3         c_boxMin;
__constant__ float3         c_boxMax;
__constant__ float3         c_spacing;
__constant__ SizeValueType3 c_volSize;
__constant__ float          c_tStep;
__constant__ float          c_radius;
__constant__ float
  c_translatedProjectionIndexTransformMatrices[SLAB_SIZE * 12]; // Can process stacks of at most SLAB_SIZE projections
__constant__ float
  c_translatedVolumeTransformMatrices[SLAB_SIZE * 12]; // Can process stacks of at most SLAB_SIZE projections
__constant__ float c_sourcePos[SLAB_SIZE * 3];         // Can process stacks of at most SLAB_SIZE projections


//_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
// K E R N E L S -_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
//_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_( S T A R T )_
//_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_

// KERNEL kernel_forwardProject
template <unsigned int VVectorLength>
__global__ void
kernel_forwardProject(const float * dev_proj_in, float * dev_proj_out, cudaTextureObject_t * dev_tex_vol)
{
  itk::SizeValueType i = blockIdx.x * blockDim.x + threadIdx.x;
  itk::SizeValueType j = blockIdx.y * blockDim.y + threadIdx.y;
  itk::SizeValueType numThread = j * c_projSize.x + i;

  if (i >= c_projSize.x || j >= c_projSize.y)
    return;

  // Declare variables used in the loop
  Ray    ray;
  float3 pixelPos;
  float  tnear, tfar;

  for (itk::SizeValueType proj = 0; proj < c_projSize.z; proj++)
  {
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

    itk::SizeValueType projOffset = numThread + proj * c_projSize.x * c_projSize.y;

    // Detect intersection with box
    if (!intersectBox(ray, &tnear, &tfar, c_boxMin, c_boxMax) || tnear >= 1.0f || tfar <= 0.f || tfar == tnear)
    {
      for (unsigned int c = 0; c < VVectorLength; c++)
        dev_proj_out[projOffset * VVectorLength + c] = dev_proj_in[projOffset * VVectorLength + c];
    }
    else
    {
      tnear = fmaxf(tnear, 0.0f); // clamp to near plane
      tfar = fminf(tfar, 1.0f);   // clamp to far plane

      // Step length in mm
      float3 dirInMM = c_spacing * ray.d;
      float  dirLengthInMM = sqrtf(dot(dirInMM, dirInMM));
      float  vStep = min(c_tStep / dirLengthInMM, tfar - tnear);
      float  mmStep = vStep * dirLengthInMM;

      // First position in the box
      float halfVStep = 0.5f * vStep;
      tnear = tnear + halfVStep;

      float sample[VVectorLength];
      float sum[VVectorLength];
      for (unsigned int c = 0; c < VVectorLength; c++)
      {
        sample[c] = 0.0f;
        sum[c] = 0.0f;
      }

      float3 pos = ray.o + tnear * ray.d;
      float3 step = vStep * ray.d;
      float  t;
      for (t = tnear; t <= tfar; t += vStep)
      {
        // Read from 3D texture from volume(s)
        for (unsigned int c = 0; c < VVectorLength; c++)
          sample[c] = tex3D<float>(dev_tex_vol[c], pos.x, pos.y, pos.z);

        // Accumulate
        for (unsigned int c = 0; c < VVectorLength; c++)
          sum[c] += sample[c];

        // Step forward
        pos += step;
      }

      // Update the output projection pixels
      for (unsigned int c = 0; c < VVectorLength; c++)
        dev_proj_out[projOffset * VVectorLength + c] = dev_proj_in[projOffset * VVectorLength + c] + sum[c] * mmStep +
                                                       sample[c] * (tfar - t + halfVStep) * dirLengthInMM;
    }
  }
}

//_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
// K E R N E L S -_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_
//_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-( E N D )-_-_
//_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_-_

///////////////////////////////////////////////////////////////////////////
// FUNCTION: CUDA_forward_project() //////////////////////////////////
void
CUDA_forward_project(itk::SizeValueType projSize[3],
                     itk::SizeValueType volSize[3],
                     float *            translatedProjectionIndexTransformMatrices,
                     float *            translatedVolumeTransformMatrices,
                     const float *      dev_proj_in,
                     float *            dev_proj_out,
                     const float *      dev_vol,
                     float              t_step,
                     float *            source_positions,
                     float              radiusCylindricalDetector,
                     float              box_min[3],
                     float              box_max[3],
                     float              spacing[3],
                     unsigned int       vectorLength)
{
  // Constant memory
  const SizeValueType3 dev_projSize = make_ulonglong3(projSize[0], projSize[1], projSize[2]);
  cudaMemcpyToSymbol(c_projSize, &dev_projSize, sizeof(dev_projSize));
  cudaMemcpyToSymbol(c_boxMin, box_min, sizeof(float3));
  cudaMemcpyToSymbol(c_boxMax, box_max, sizeof(float3));
  cudaMemcpyToSymbol(c_spacing, spacing, sizeof(float3));
  const SizeValueType3 dev_volSize = make_ulonglong3(volSize[0], volSize[1], volSize[2]);
  cudaMemcpyToSymbol(c_volSize, &dev_volSize, sizeof(dev_volSize));
  cudaMemcpyToSymbol(c_tStep, &t_step, sizeof(float));
  cudaMemcpyToSymbol(c_radius, &radiusCylindricalDetector, sizeof(float));

  dim3 dimBlock = dim3(16, 16, 1);
  dim3 dimGrid = dim3(iDivUp(projSize[0], dimBlock.x), iDivUp(projSize[1], dimBlock.x));

  // Copy the source position matrix into a float3 in constant memory
  cudaMemcpyToSymbol(c_sourcePos, &(source_positions[0]), 3 * sizeof(float) * projSize[2]);

  // Copy the projection matrices into constant memory
  cudaMemcpyToSymbol(c_translatedProjectionIndexTransformMatrices,
                     &(translatedProjectionIndexTransformMatrices[0]),
                     12 * sizeof(float) * projSize[2]);
  cudaMemcpyToSymbol(
    c_translatedVolumeTransformMatrices, &(translatedVolumeTransformMatrices[0]), 12 * sizeof(float) * projSize[2]);

  // Prepare texture objects
  std::vector<cudaArray *>         volComponentArrays;
  std::vector<cudaTextureObject_t> tex_vol;
  prepareVectorTextureObject(volSize, dev_vol, volComponentArrays, vectorLength, tex_vol, false, cudaAddressModeClamp);

  // Copy them to a device pointer, since it will have to be de-referenced in the kernels
  cudaTextureObject_t * dev_tex_vol;
  cudaMalloc(&dev_tex_vol, vectorLength * sizeof(cudaTextureObject_t));
  cudaMemcpy(dev_tex_vol, tex_vol.data(), vectorLength * sizeof(cudaTextureObject_t), cudaMemcpyHostToDevice);

  // Run the kernel. Since "vectorLength" is passed as a function argument, not as a template argument,
  // the compiler can't assume it's constant, and a dirty trick has to be used.
  // I did not manage to make CUDA_forward_project templated over vectorLength,
  // which would be the best solution
  switch (vectorLength)
  {
    case 1:
      kernel_forwardProject<1><<<dimGrid, dimBlock>>>(dev_proj_in, dev_proj_out, dev_tex_vol);
      break;

    case 2:
      kernel_forwardProject<2><<<dimGrid, dimBlock>>>(dev_proj_in, dev_proj_out, dev_tex_vol);
      break;

    case 3:
      kernel_forwardProject<3><<<dimGrid, dimBlock>>>(dev_proj_in, dev_proj_out, dev_tex_vol);
      break;

    case 4:
      kernel_forwardProject<4><<<dimGrid, dimBlock>>>(dev_proj_in, dev_proj_out, dev_tex_vol);
      break;

    case 5:
      kernel_forwardProject<5><<<dimGrid, dimBlock>>>(dev_proj_in, dev_proj_out, dev_tex_vol);
      break;

    default:
    {
      itkGenericExceptionMacro("Vector length " << vectorLength << " is not supported.");
    }
  }
  CUDA_CHECK_ERROR;

  // Cleanup
  for (unsigned int c = 0; c < vectorLength; c++)
  {
    cudaFreeArray((cudaArray *)volComponentArrays[c]);
    CUDA_CHECK_ERROR;
    cudaDestroyTextureObject(tex_vol[c]);
    CUDA_CHECK_ERROR;
  }
  cudaFree(dev_tex_vol);
  CUDA_CHECK_ERROR;
}
