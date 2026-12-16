#include "rtkTest.h"
#include "rtkConstantImageSource.h"
#include "rtkDrawEllipsoidImageFilter.h"
#include "rtkImageToVectorImageFilter.h"
#include "rtkMechlemOneStepSpectralReconstructionFilter.h"
#include "rtkRayEllipsoidIntersectionImageFilter.h"
#include "rtkSpectralForwardModelImageFilter.h"
#include "rtkVectorImageToImageFilter.h"

#ifdef USE_CUDA
#  include "itkCudaImage.h"
#endif

#include <itkComposeImageFilter.h>
#include <itkChangeInformationImageFilter.h>
#include <itkImageDuplicator.h>
#include <itkImageFileReader.h>
#include <itkImportImageFilter.h>
#include <itkPermuteAxesImageFilter.h>
#include <itkTestingMacros.h>
#include <itkVectorIndexSelectionCastImageFilter.h>

/**
 * \file rtkspectralonesteptest.cxx
 *
 * \brief Functional test for Mechlem one-step spectral reconstruction
 *
 * This test generates the projections of a multi-material phantom and reconstructs
 * from them using the MechlemOneStep algorithm with different backprojectors (Voxel-Based,
 * Joseph).
 *
 * \author Cyril Mory
 */

int
rtkspectralonesteptest(int argc, char * argv[])
{
  if (argc < 4)
  {
    std::cerr << "Usage: " << std::endl;
    std::cerr << argv[0] << "  incident_spectrum  detector_response  material_attenuations" << std::endl;
    return EXIT_FAILURE;
  }

  constexpr unsigned int Dimension = 3;
  constexpr unsigned int nBins = 5;
  constexpr unsigned int nMaterials = 3;
  constexpr unsigned int nEnergies = 150;
  using DataType = float;
  using MaterialPixelType = itk::Vector<DataType, nMaterials>;
  using MeasuredProjectionsPixelType = itk::Vector<DataType, nBins>;

  using VectorImageType = typename itk::VectorImage<DataType, Dimension>;

#ifdef USE_CUDA
  using MaterialVolumeType = itk::CudaImage<MaterialPixelType, Dimension>;
  using MeasuredProjectionsType = itk::CudaImage<MeasuredProjectionsPixelType, Dimension>;
  using IncidentSpectrumImageType = itk::CudaImage<DataType, Dimension>;
  using DetectorResponseImageType = itk::CudaImage<DataType, Dimension - 1>;
  using MaterialAttenuationsImageType = itk::CudaImage<DataType, Dimension - 1>;
  using SingleComponentImageType = itk::CudaImage<DataType, Dimension>;
#else
  using MaterialVolumeType = itk::Image<MaterialPixelType, Dimension>;
  using MeasuredProjectionsType = itk::Image<MeasuredProjectionsPixelType, Dimension>;
  using IncidentSpectrumImageType = itk::Image<DataType, Dimension>;
  using DetectorResponseImageType = itk::Image<DataType, Dimension - 1>;
  using MaterialAttenuationsImageType = itk::Image<DataType, Dimension - 1>;
  using SingleComponentImageType = itk::Image<DataType, Dimension>;
#endif
#ifndef ITK_FUTURE_LEGACY_REMOVE
  using ScalarSpectrumImageType = itk::Image<DataType, Dimension>;
  using VectorSpectrumImageType = itk::VectorImage<DataType, Dimension - 1>;
  using PermuteIncidentSpectrumFilterType = itk::PermuteAxesImageFilter<ScalarSpectrumImageType>;
  using ChangeIncidentSpectrumInformationFilterType = itk::ChangeInformationImageFilter<ScalarSpectrumImageType>;
  using IncidentSpectrumToVectorFilterType =
    rtk::ImageToVectorImageFilter<ScalarSpectrumImageType, VectorSpectrumImageType>;
  using VectorSpectrumToScalarFilterType =
    rtk::VectorImageToImageFilter<VectorSpectrumImageType, ScalarSpectrumImageType>;
#endif


  // Cast filters to convert between vector image types
  using CastMeasuredProjectionsFilterType = itk::CastImageFilter<VectorImageType, MeasuredProjectionsType>;

  // Read all inputs
  auto incidentSpectrumReader = itk::ImageFileReader<IncidentSpectrumImageType>::New();
  incidentSpectrumReader->SetFileName(argv[1]);
  incidentSpectrumReader->Update();

#ifndef ITK_FUTURE_LEGACY_REMOVE
  auto scalarIncidentSpectrumReader = itk::ImageFileReader<ScalarSpectrumImageType>::New();
  scalarIncidentSpectrumReader->SetFileName(argv[1]);
  scalarIncidentSpectrumReader->Update();
#endif

  auto detectorResponseReader = itk::ImageFileReader<DetectorResponseImageType>::New();
  detectorResponseReader->SetFileName(argv[2]);
  detectorResponseReader->Update();

  auto materialAttenuationsReader = itk::ImageFileReader<MaterialAttenuationsImageType>::New();
  materialAttenuationsReader->SetFileName(argv[3]);
  materialAttenuationsReader->Update();

#if FAST_TESTS_NO_CHECKS
  constexpr unsigned int NumberOfProjectionImages = 4;
#else
  constexpr unsigned int NumberOfProjectionImages = 32;
#endif

  // Define the material concentrations
  MaterialPixelType concentrations;
  concentrations[0] = 0.002; // Iodine
  concentrations[1] = 0.001; // Gadolinium
  concentrations[2] = 1;     // Water

  // Constant image sources
  using ConstantImageSourceType = rtk::ConstantImageSource<SingleComponentImageType>;

  // Generate a blank volume
  auto tomographySource = ConstantImageSourceType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(tomographySource, ConstantImageSource, ImageSource);

#if FAST_TESTS_NO_CHECKS
  auto origin = itk::MakePoint(-64., -64., -64.);
  auto size = itk::MakeSize(2, 2, 2);
  auto spacing = itk::MakeVector(128., 128., 128.);
#else
  auto origin = itk::MakePoint(-124., -124., -124.);
  auto size = itk::MakeSize(32, 32, 32);
  auto spacing = itk::MakeVector(8., 8., 8.);
#endif
  tomographySource->SetOrigin(origin);
  tomographySource->SetSpacing(spacing);
  tomographySource->SetSize(size);
  tomographySource->SetConstant(0.);
  tomographySource->Update();

  // Generate a blank set of material volumes
  auto materialVolumeSource = rtk::ConstantImageSource<MaterialVolumeType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(materialVolumeSource, ConstantImageSource, ImageSource);

  materialVolumeSource->SetInformationFromImage(tomographySource->GetOutput());
  materialVolumeSource->SetConstant(itk::NumericTraits<MaterialPixelType>::ZeroValue());

  // Generate a blank set of projections
  auto projectionsSource = ConstantImageSourceType::New();
#if FAST_TESTS_NO_CHECKS
  origin = itk::MakePoint(-128., -128., 0.);
  size = itk::MakeSize(2, 2, NumberOfProjectionImages);
  spacing = itk::MakeVector(256., 256., 256.);
#else
  origin = itk::MakePoint(-240., -240., 0.);
  size = itk::MakeSize(32, 64, NumberOfProjectionImages);
  spacing = itk::MakeVector(16., 16., 16.);
#endif
  projectionsSource->SetOrigin(origin);
  projectionsSource->SetSpacing(spacing);
  projectionsSource->SetSize(size);
  projectionsSource->SetConstant(0.);
  projectionsSource->Update();

  // Create a vectorImage of blank photon counts
  using vMeasuredProjectionsType = itk::VectorImage<DataType, Dimension>;
  auto vMeasuredProjections = vMeasuredProjectionsType::New();
  vMeasuredProjections->CopyInformation(projectionsSource->GetOutput());
  vMeasuredProjections->SetVectorLength(nBins);
  vMeasuredProjections->SetRegions(vMeasuredProjections->GetLargestPossibleRegion());
  vMeasuredProjections->Allocate();
  itk::VariableLengthVector<DataType> vZeros;
  vZeros.SetSize(nBins);
  vZeros.Fill(0);
  vMeasuredProjections->FillBuffer(vZeros);

  // Geometry object
  auto geometry = rtk::ThreeDCircularProjectionGeometry::New();
  for (unsigned int noProj = 0; noProj < NumberOfProjectionImages; noProj++)
    geometry->AddProjection(600., 1200., noProj * 360. / NumberOfProjectionImages);

  // Create ellipsoid PROJECTIONS
  using REIType = rtk::RayEllipsoidIntersectionImageFilter<SingleComponentImageType, SingleComponentImageType>;
  REIType::Pointer rei;

  rei = REIType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(rei, RayEllipsoidIntersectionImageFilter, RayConvexIntersectionImageFilter);

  rei->SetAngle(0.);
  rei->SetCenter({});
  rei->SetAxis(itk::MakeVector(90., 90., 90.));
  rei->SetInput(projectionsSource->GetOutput());
  rei->SetGeometry(geometry);

  // Create reference volume (3D ellipsoid).
  auto dsl = rtk::DrawEllipsoidImageFilter<SingleComponentImageType, SingleComponentImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(dsl, DrawEllipsoidImageFilter, DrawConvexImageFilter);

  dsl->SetInput(tomographySource->GetOutput());

  // Generate one set of projections and one reference volume per material, and assemble them
  SingleComponentImageType::Pointer projs[nMaterials];
  SingleComponentImageType::Pointer vols[nMaterials];
  auto                              composeProjs = itk::ComposeImageFilter<SingleComponentImageType>::New();
  auto composeVols = itk::ComposeImageFilter<SingleComponentImageType, MaterialVolumeType>::New();
  for (unsigned int mat = 0; mat < nMaterials; mat++)
  {
    rei->SetDensity(concentrations[mat]);
    TRY_AND_EXIT_ON_ITK_EXCEPTION(rei->Update());
    projs[mat] = rei->GetOutput();
    projs[mat]->DisconnectPipeline();
    composeProjs->SetInput(mat, projs[mat]);

    dsl->SetDensity(concentrations[mat]);
    TRY_AND_EXIT_ON_ITK_EXCEPTION(dsl->Update());
    vols[mat] = dsl->GetOutput();
    vols[mat]->DisconnectPipeline();
    composeVols->SetInput(mat, vols[mat]);
  }
  composeProjs->Update();
  composeVols->Update();

  // Apply spectral forward model to turn material projections into photon counts
  auto forward = rtk::SpectralForwardModelImageFilter<itk::VectorImage<DataType, Dimension>,
                                                      vMeasuredProjectionsType,
                                                      IncidentSpectrumImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(forward, SpectralForwardModelImageFilter, InPlaceImageFilter);

  forward->SetInputDecomposedProjections(composeProjs->GetOutput());
  forward->SetInputMeasuredProjections(vMeasuredProjections);
  forward->SetInputIncidentSpectrum(incidentSpectrumReader->GetOutput());
  forward->SetDetectorResponse(detectorResponseReader->GetOutput());
  forward->SetMaterialAttenuations(materialAttenuationsReader->GetOutput());
  itk::VariableLengthVector<double> thresholds;
  thresholds.SetSize(nBins + 1);
  thresholds[0] = 25;
  thresholds[1] = 40;
  thresholds[2] = 55;
  thresholds[3] = 70;
  thresholds[4] = 85;
  thresholds[5] = detectorResponseReader->GetOutput()->GetLargestPossibleRegion().GetSize()[1];
  forward->SetThresholds(thresholds);
  ITK_TEST_SET_GET_VALUE(thresholds, forward->GetThresholds());
  forward->Update();

  // Convert the itk::VectorImage<> returned by "forward" into
  // an itk::Image<itk::Vector<>>
  auto castMeasuredProjections = CastMeasuredProjectionsFilterType::New();
  castMeasuredProjections->SetInput(forward->GetOutput());

  // Read the material attenuations image as a matrix
  MaterialAttenuationsImageType::IndexType indexMat;
  vnl_matrix<DataType>                     materialAttenuationsMatrix(nEnergies, nMaterials);
  for (unsigned int energy = 0; energy < nEnergies; energy++)
  {
    indexMat[1] = energy;
    for (unsigned int material = 0; material < nMaterials; material++)
    {
      indexMat[0] = material;
      materialAttenuationsMatrix[energy][material] = materialAttenuationsReader->GetOutput()->GetPixel(indexMat);
    }
  }

  // Read the detector response image as a matrix, and bin it
  vnl_matrix<DataType> drm =
    rtk::SpectralBinDetectorResponse<DataType>(detectorResponseReader->GetOutput(), thresholds, nEnergies);

  // Reconstruct using Mechlem
  using MechlemType = rtk::
    MechlemOneStepSpectralReconstructionFilter<MaterialVolumeType, MeasuredProjectionsType, IncidentSpectrumImageType>;
  auto mechlemOneStep = MechlemType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(
    mechlemOneStep, MechlemOneStepSpectralReconstructionFilter, IterativeConeBeamReconstructionFilter);

  mechlemOneStep->SetForwardProjectionFilter(MechlemType::FP_JOSEPH); // Joseph
  mechlemOneStep->SetInputMaterialVolumes(materialVolumeSource->GetOutput());
  mechlemOneStep->SetInputMeasuredProjections(castMeasuredProjections->GetOutput());
  mechlemOneStep->SetInputIncidentSpectrum(incidentSpectrumReader->GetOutput());
  mechlemOneStep->SetBinnedDetectorResponse(drm);
  mechlemOneStep->SetMaterialAttenuations(materialAttenuationsMatrix);
  mechlemOneStep->SetGeometry(geometry);
  constexpr int numberOfIterations = 5;
  mechlemOneStep->SetNumberOfIterations(numberOfIterations);
  ITK_TEST_SET_GET_VALUE(numberOfIterations, mechlemOneStep->GetNumberOfIterations());
  constexpr int resetNesterovEvery = itk::NumericTraits<int>::max();
  mechlemOneStep->SetResetNesterovEvery(resetNesterovEvery);
  ITK_TEST_SET_GET_VALUE(resetNesterovEvery, mechlemOneStep->GetResetNesterovEvery());

  std::cout << "\n\n****** Case 1: Joseph Backprojector ******" << std::endl;

  mechlemOneStep->SetBackProjectionFilter(MechlemType::BP_JOSEPH);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(mechlemOneStep->Update());

  CheckVectorImageQuality<MaterialVolumeType>(mechlemOneStep->GetOutput(), composeVols->GetOutput(), 0.08, 22, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

#ifdef USE_CUDA
  std::cout << "\n\n****** Case 1b: CUDA ray-cast Backprojector ******" << std::endl;

  mechlemOneStep->SetForwardProjectionFilter(MechlemType::FP_CUDARAYCAST);
  mechlemOneStep->SetBackProjectionFilter(MechlemType::BP_CUDARAYCAST);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(mechlemOneStep->Update());

  CheckVectorImageQuality<MaterialVolumeType>(mechlemOneStep->GetOutput(), composeVols->GetOutput(), 0.08, 22, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

  mechlemOneStep->SetForwardProjectionFilter(MechlemType::FP_JOSEPH);
#endif

  std::cout << "\n\n****** Case 2: Voxel-based Backprojector ******" << std::endl;

  mechlemOneStep->SetBackProjectionFilter(MechlemType::BP_VOXELBASED);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(mechlemOneStep->Update());

  CheckVectorImageQuality<MaterialVolumeType>(mechlemOneStep->GetOutput(), composeVols->GetOutput(), 0.08, 22, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

  std::cout << "\n\n****** Case 3: Voxel-based Backprojector, 4 subsets, with regularization  ******" << std::endl;

  mechlemOneStep->SetBackProjectionFilter(MechlemType::BP_VOXELBASED);
  constexpr int numberOfSubsets = 4;
  mechlemOneStep->SetNumberOfSubsets(numberOfSubsets);
  ITK_TEST_SET_GET_VALUE(numberOfSubsets, mechlemOneStep->GetNumberOfSubsets());
  mechlemOneStep->SetNumberOfIterations(2);
  MaterialVolumeType::RegionType::SizeType radius;
  radius.Fill(1);
  MaterialVolumeType::PixelType weights;
  weights.Fill(1);
  mechlemOneStep->SetRegularizationRadius(radius);
  ITK_TEST_SET_GET_VALUE(radius, mechlemOneStep->GetRegularizationRadius());
  mechlemOneStep->SetRegularizationWeights(weights);
  ITK_TEST_SET_GET_VALUE(weights, mechlemOneStep->GetRegularizationWeights());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(mechlemOneStep->Update());

  CheckVectorImageQuality<MaterialVolumeType>(mechlemOneStep->GetOutput(), composeVols->GetOutput(), 0.08, 23, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

  // Ray-based backprojectors (Joseph and CUDA ray-cast) integrate in mm rather than
  // voxel units, so the data-fidelity gradient and Hessian scale with voxel spacing (8 mm).
  // Scale the regularization weights accordingly to maintain the same regularization strength.
  MaterialVolumeType::PixelType rayBasedWeights;
  rayBasedWeights.Fill(tomographySource->GetOutput()->GetSpacing()[0]);

#ifdef USE_CUDA
  std::cout << "\n\n****** Case 4a: CUDA ray-cast Backprojector, 4 subsets, with regularization ******" << std::endl;

  mechlemOneStep->SetForwardProjectionFilter(MechlemType::FP_CUDARAYCAST);
  mechlemOneStep->SetBackProjectionFilter(MechlemType::BP_CUDARAYCAST);
  mechlemOneStep->SetRegularizationWeights(rayBasedWeights);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(mechlemOneStep->Update());

  CheckVectorImageQuality<MaterialVolumeType>(mechlemOneStep->GetOutput(), composeVols->GetOutput(), 0.08, 23, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

  std::cout << "\n\n****** Case 4b: CUDA voxel-based Backprojector, 4 subsets, with regularization ******" << std::endl;

  mechlemOneStep->SetForwardProjectionFilter(MechlemType::FP_CUDARAYCAST);
  mechlemOneStep->SetBackProjectionFilter(MechlemType::BP_CUDAVOXELBASED);
  mechlemOneStep->SetRegularizationWeights(weights);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(mechlemOneStep->Update());

  CheckVectorImageQuality<MaterialVolumeType>(mechlemOneStep->GetOutput(), composeVols->GetOutput(), 0.08, 23, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;
#else
  mechlemOneStep->SetBackProjectionFilter(MechlemType::BP_VOXELBASED);
  mechlemOneStep->SetRegularizationWeights(weights);
#endif

#ifdef USE_CUDA
  std::cout
    << "\n\n****** Case 5: CUDA voxel-based Backprojector, 4 subsets, with regularization, itkVectorImage inputs ******"
    << std::endl;
#else
  std::cout
    << "\n\n****** Case 4: Voxel-based Backprojector, 4 subsets, with regularization, itkVectorImage inputs ******"
    << std::endl;
#endif
  // Add a cast to itkVectorImage, to test the overloaded SetInputMaterialVolumes method
  auto castMaterials = itk::CastImageFilter<MaterialVolumeType, VectorImageType>::New();
  castMaterials->SetInput(materialVolumeSource->GetOutput());
  mechlemOneStep->SetInputMaterialVolumes(castMaterials->GetOutput());

  // Remove the cast from itkVectorImage, to test the overloaded SetInputMeasuredProjections method
  mechlemOneStep->SetInputMeasuredProjections(forward->GetOutput());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(mechlemOneStep->Update());

  CheckVectorImageQuality<MaterialVolumeType>(mechlemOneStep->GetOutput(), composeVols->GetOutput(), 0.08, 23, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;

#ifndef ITK_FUTURE_LEGACY_REMOVE
  auto scalarIncidentSpectrumResult = itk::ImageDuplicator<MaterialVolumeType>::New();
  scalarIncidentSpectrumResult->SetInputImage(mechlemOneStep->GetOutput());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(scalarIncidentSpectrumResult->Update())

  auto permuteIncidentSpectrum = PermuteIncidentSpectrumFilterType::New();
  permuteIncidentSpectrum->SetInput(scalarIncidentSpectrumReader->GetOutput());
  typename PermuteIncidentSpectrumFilterType::PermuteOrderArrayType order;
  order[0] = 1;
  order[1] = 2;
  order[2] = 0;
  permuteIncidentSpectrum->SetOrder(order);

  auto changeIncidentSpectrumInformation = ChangeIncidentSpectrumInformationFilterType::New();
  changeIncidentSpectrumInformation->SetInput(permuteIncidentSpectrum->GetOutput());
  typename ScalarSpectrumImageType::DirectionType identityDirection;
  identityDirection.SetIdentity();
  changeIncidentSpectrumInformation->SetOutputDirection(identityDirection);
  changeIncidentSpectrumInformation->ChangeDirectionOn();

  auto vectorIncidentSpectrum = IncidentSpectrumToVectorFilterType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(vectorIncidentSpectrum, ImageToVectorImageFilter, ImageToImageFilter);

  vectorIncidentSpectrum->SetInput(changeIncidentSpectrumInformation->GetOutput());

  // Validate the test input itself: the vector spectrum must round-trip to the original scalar spectrum before it is
  // used to compare the overloaded SetInputIncidentSpectrum path.
  auto scalarIncidentSpectrumFromVector = VectorSpectrumToScalarFilterType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(scalarIncidentSpectrumFromVector, VectorImageToImageFilter, ImageToImageFilter);

  scalarIncidentSpectrumFromVector->SetInput(vectorIncidentSpectrum->GetOutput());

  auto inversePermuteIncidentSpectrum = PermuteIncidentSpectrumFilterType::New();
  inversePermuteIncidentSpectrum->SetInput(scalarIncidentSpectrumFromVector->GetOutput());
  order[0] = 2;
  order[1] = 0;
  order[2] = 1;
  inversePermuteIncidentSpectrum->SetOrder(order);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(inversePermuteIncidentSpectrum->Update())
  CheckImageQuality<ScalarSpectrumImageType>(
    inversePermuteIncidentSpectrum->GetOutput(), scalarIncidentSpectrumReader->GetOutput(), 1e-7, 120, 1000.0);

#  ifdef USE_CUDA
  std::cout << "\n\n****** Case 6: CUDA voxel-based Backprojector, 4 subsets, with regularization, "
               "itkVectorImage incident spectrum converted from scalar input ******"
            << std::endl;
#  else
  std::cout << "\n\n****** Case 5: Voxel-based Backprojector, 4 subsets, with regularization, "
               "itkVectorImage incident spectrum converted from scalar input ******"
            << std::endl;
#  endif

  mechlemOneStep->SetInputIncidentSpectrum(vectorIncidentSpectrum->GetOutput());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(mechlemOneStep->Update());

  CheckVectorImageQuality<MaterialVolumeType>(
    mechlemOneStep->GetOutput(), scalarIncidentSpectrumResult->GetOutput(), 1e-7, 10, 1.0);
  CheckVectorImageQuality<MaterialVolumeType>(mechlemOneStep->GetOutput(), composeVols->GetOutput(), 0.08, 23, 2.0);
  std::cout << "\n\nTest PASSED! " << std::endl;
#endif

  return EXIT_SUCCESS;
}
