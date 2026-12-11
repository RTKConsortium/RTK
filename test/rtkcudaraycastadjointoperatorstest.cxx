#include "rtkMacro.h"
#include "itkRandomImageSource.h"
#include "itkTestingMacros.h"
#include "rtkConstantImageSource.h"
#include "rtkCudaForwardProjectionImageFilter.h"
#include "rtkCudaRayCastBackProjectionImageFilter.h"
#include "rtkTest.h"

/**
 * \file rtkcudaraycastadjointoperatorstest.cxx
 *
 * \brief Tests whether CUDA ray cast forward and back projectors are matched
 *
 * This test generates a random volume "v" and a random set of projections "p",
 * and compares the scalar products <Rv , p> and <v, R* p>, where R is the
 * CUDA ray cast forward projector and R* is the CUDA ray cast back projector. If R* is indeed
 * the adjoint of R, these scalar products are equal.
 *
 * \author Cyril Mory
 */

int
rtkcudaraycastadjointoperatorstest(int, char *[])
{
  constexpr unsigned int Dimension = 3;
  using OutputPixelType = float;

#ifdef USE_CUDA
  using OutputImageType = itk::CudaImage<OutputPixelType, Dimension>;
#else
  using OutputImageType = itk::Image<OutputPixelType, Dimension>;
#endif

#if FAST_TESTS_NO_CHECKS
  constexpr unsigned int NumberOfProjectionImages = 3;
#else
  constexpr unsigned int NumberOfProjectionImages = 180;
#endif


  // Random image sources
  using RandomImageSourceType = itk::RandomImageSource<OutputImageType>;
  auto randomVolumeSource = RandomImageSourceType::New();
  auto randomProjectionsSource = RandomImageSourceType::New();

  // Constant sources
  using ConstantImageSourceType = rtk::ConstantImageSource<OutputImageType>;
  auto constantVolumeSource = ConstantImageSourceType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(constantVolumeSource, ConstantImageSource, ImageSource);
  auto constantProjectionsSource = ConstantImageSourceType::New();

  // Volume metadata
  auto origin = itk::MakePoint(-127., -127., -127.);
#if FAST_TESTS_NO_CHECKS
  auto spacing = itk::MakeVector(252., 252., 252.);
  auto size = itk::MakeSize(2, 2, 2);
#else
  auto spacing = itk::MakeVector(4., 4., 4.);
  auto size = itk::MakeSize(64, 64, 64);
#endif
  randomVolumeSource->SetOrigin(origin);
  randomVolumeSource->SetSpacing(spacing);
  randomVolumeSource->SetSize(size);
  randomVolumeSource->SetMin(0.);
  randomVolumeSource->SetMax(1.);

  constantVolumeSource->SetOrigin(origin);
  constantVolumeSource->SetSpacing(spacing);
  constantVolumeSource->SetSize(size);
  constantVolumeSource->SetConstant(0.);

  // Projections metadata
  origin = itk::MakePoint(-255., -255., -255.);
#if FAST_TESTS_NO_CHECKS
  spacing = itk::MakeVector(504., 504., 504.);
  size = itk::MakeSize(2, 2, NumberOfProjectionImages);
#else
  spacing = itk::MakeVector(8., 8., 8.);
  size = itk::MakeSize(64, 64, NumberOfProjectionImages);
#endif
  randomProjectionsSource->SetOrigin(origin);
  randomProjectionsSource->SetSpacing(spacing);
  randomProjectionsSource->SetSize(size);
  randomProjectionsSource->SetMin(0.);
  randomProjectionsSource->SetMax(100.);

  constantProjectionsSource->SetOrigin(origin);
  constantProjectionsSource->SetSpacing(spacing);
  constantProjectionsSource->SetSize(size);
  constantProjectionsSource->SetConstant(0.);

  // Update all sources
  TRY_AND_EXIT_ON_ITK_EXCEPTION(randomVolumeSource->Update());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(constantVolumeSource->Update());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(randomProjectionsSource->Update());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(constantProjectionsSource->Update());

  // Geometry object
  auto geometry = rtk::ThreeDCircularProjectionGeometry::New();
  for (unsigned int noProj = 0; noProj < NumberOfProjectionImages; noProj++)
    geometry->AddProjection(600., 1200., noProj * 360. / NumberOfProjectionImages);

  std::cout << "\n\n****** CUDA ray cast Forward projector, flat panel detector ******" << std::endl;

  auto fw = rtk::CudaForwardProjectionImageFilter<OutputImageType, OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(fw, CudaForwardProjectionImageFilter, ForwardProjectionImageFilter);
  fw->SetInput(0, constantProjectionsSource->GetOutput());
  fw->SetInput(1, randomVolumeSource->GetOutput());
  fw->SetGeometry(geometry);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(fw->Update());

  std::cout << "\n\n****** CUDA ray cast Back projector, flat panel detector ******" << std::endl;

  auto bp = rtk::CudaRayCastBackProjectionImageFilter<OutputImageType, OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(bp, CudaRayCastBackProjectionImageFilter, CudaInPlaceImageFilter);
  bp->SetInput(0, constantVolumeSource->GetOutput());
  bp->SetInput(1, randomProjectionsSource->GetOutput());
  bp->SetGeometry(geometry.GetPointer());

  TRY_AND_EXIT_ON_ITK_EXCEPTION(bp->Update());

  CheckScalarProducts<OutputImageType, OutputImageType>(
    randomVolumeSource->GetOutput(), bp->GetOutput(), randomProjectionsSource->GetOutput(), fw->GetOutput());
  std::cout << "\n\nTest PASSED! " << std::endl;

  // Start over with cylindrical detector
  geometry->SetRadiusCylindricalDetector(200);
  std::cout << "\n\n****** CUDA ray cast Forward projector, cylindrical detector ******" << std::endl;

  fw->SetGeometry(geometry);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(fw->Update());

  std::cout << "\n\n****** CUDA ray cast Back projector, cylindrical detector ******" << std::endl;

  bp->SetGeometry(geometry.GetPointer());

  TRY_AND_EXIT_ON_ITK_EXCEPTION(bp->Update());

  CheckScalarProducts<OutputImageType, OutputImageType>(
    randomVolumeSource->GetOutput(), bp->GetOutput(), randomProjectionsSource->GetOutput(), fw->GetOutput());
  std::cout << "\n\nTest PASSED! " << std::endl;

  // Test with vector pixel type (distinct values per component, flat & cylindrical, in-place & out-of-place)
  constexpr unsigned int VectorLength = 3;
  using VectorPixelType = itk::Vector<OutputPixelType, VectorLength>;
#ifdef USE_CUDA
  using VectorImageType = itk::CudaImage<VectorPixelType, Dimension>;
#else
  using VectorImageType = itk::Image<VectorPixelType, Dimension>;
#endif

  auto vectorRandomVolume = VectorImageType::New();
  vectorRandomVolume->CopyInformation(randomVolumeSource->GetOutput());
  vectorRandomVolume->SetRegions(randomVolumeSource->GetOutput()->GetLargestPossibleRegion());
  vectorRandomVolume->Allocate();

  itk::ImageRegionIterator<VectorImageType> vVolIt(vectorRandomVolume, vectorRandomVolume->GetLargestPossibleRegion());
  itk::ImageRegionConstIterator<OutputImageType> sVolIt(randomVolumeSource->GetOutput(),
                                                        randomVolumeSource->GetOutput()->GetLargestPossibleRegion());
  while (!vVolIt.IsAtEnd())
  {
    VectorPixelType px;
    px[0] = sVolIt.Get();
    px[1] = 0.5f * sVolIt.Get() + 0.1f;
    px[2] = 1.5f * sVolIt.Get();
    vVolIt.Set(px);
    ++vVolIt;
    ++sVolIt;
  }

  auto vectorRandomProjections = VectorImageType::New();
  vectorRandomProjections->CopyInformation(randomProjectionsSource->GetOutput());
  vectorRandomProjections->SetRegions(randomProjectionsSource->GetOutput()->GetLargestPossibleRegion());
  vectorRandomProjections->Allocate();

  itk::ImageRegionIterator<VectorImageType>      vProjIt(vectorRandomProjections,
                                                    vectorRandomProjections->GetLargestPossibleRegion());
  itk::ImageRegionConstIterator<OutputImageType> sProjIt(
    randomProjectionsSource->GetOutput(), randomProjectionsSource->GetOutput()->GetLargestPossibleRegion());
  while (!vProjIt.IsAtEnd())
  {
    VectorPixelType px;
    px[0] = sProjIt.Get();
    px[1] = 2.0f * sProjIt.Get();
    px[2] = 0.25f * sProjIt.Get() + 1.0f;
    vProjIt.Set(px);
    ++vProjIt;
    ++sProjIt;
  }

  auto vectorConstantVolumeSource = rtk::ConstantImageSource<VectorImageType>::New();
  vectorConstantVolumeSource->SetInformationFromImage(constantVolumeSource->GetOutput());
  vectorConstantVolumeSource->SetConstant(itk::NumericTraits<VectorPixelType>::ZeroValue());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(vectorConstantVolumeSource->Update());

  auto vectorConstantProjectionsSource = rtk::ConstantImageSource<VectorImageType>::New();
  vectorConstantProjectionsSource->SetInformationFromImage(constantProjectionsSource->GetOutput());
  vectorConstantProjectionsSource->SetConstant(itk::NumericTraits<VectorPixelType>::ZeroValue());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(vectorConstantProjectionsSource->Update());

  for (double radius : { 0., 200. })
  {
    geometry->SetRadiusCylindricalDetector(radius);

    std::cout << "\n\n****** CUDA Vector ray cast Forward projector (radius=" << radius << ") ******" << std::endl;
    auto vfw = rtk::CudaForwardProjectionImageFilter<VectorImageType, VectorImageType>::New();
    ITK_EXERCISE_BASIC_OBJECT_METHODS(vfw, CudaForwardProjectionImageFilter, ForwardProjectionImageFilter);
    vfw->SetInput(0, vectorConstantProjectionsSource->GetOutput());
    vfw->SetInput(1, vectorRandomVolume);
    vfw->SetGeometry(geometry);
    vfw->SetInPlace(false);
    TRY_AND_EXIT_ON_ITK_EXCEPTION(vfw->Update());

    for (bool inPlace : { true, false })
    {
      std::cout << "\n\n****** CUDA Vector ray cast Back projector (radius=" << radius << ", inPlace=" << inPlace
                << ") ******" << std::endl;
      vectorConstantVolumeSource->Update();
      auto vbp = rtk::CudaRayCastBackProjectionImageFilter<VectorImageType, VectorImageType>::New();
      ITK_EXERCISE_BASIC_OBJECT_METHODS(vbp, CudaRayCastBackProjectionImageFilter, CudaInPlaceImageFilter);
      vbp->SetInput(0, vectorConstantVolumeSource->GetOutput());
      vbp->SetInput(1, vectorRandomProjections);
      vbp->SetGeometry(geometry.GetPointer());
      vbp->SetInPlace(inPlace);
      TRY_AND_EXIT_ON_ITK_EXCEPTION(vbp->Update());

      CheckVectorScalarProducts<VectorImageType, VectorImageType>(
        vectorRandomVolume, vbp->GetOutput(), vectorRandomProjections, vfw->GetOutput());
      std::cout << "\n\nTest PASSED! " << std::endl;
    }
  }

  return EXIT_SUCCESS;
}
