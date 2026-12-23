#include "rtkTest.h"
#include "rtkConfiguration.h"
#include "rtkConstantImageSource.h"
#include "rtkMacro.h"
#include "rtkRayEllipsoidIntersectionImageFilter.h"
#include "rtkSimplexSpectralProjectionsDecompositionImageFilter.h"
#include "rtkSpectralForwardModelImageFilter.h"
#include <itkCastImageFilter.h>
#include <itkImageFileReader.h>
#include <itkImageRegionConstIterator.h>
#include <itkTestingMacros.h>

/**
 * \file rtkdecomposespectralprojectionstest.cxx
 *
 * \brief Functional test for the filters performing spectral forward model and spectral projections' material
 * decomposition
 *
 * This test generates analytical projections of a small phantom made of cylinder of water,
 * iodine and gadolinium, computes the expected photon counts in each detector bin in the
 * noiseless case, and performs a material decomposition on the photon counts to recover
 * the analytical projections.
 *
 * \author Cyril Mory
 */

int
rtkdecomposespectralprojectionstest(int argc, char * argv[])
{
  if (argc < 4)
  {
    std::cerr << "Usage: " << std::endl;
    std::cerr << argv[0] << "  incident_spectrum  detector_response  material_attenuations" << std::endl;
    return EXIT_FAILURE;
  }

  using PixelValueType = float;
  constexpr unsigned int Dimension = 3;
  using OutputImageType = itk::Image<PixelValueType, Dimension>;

  using DecomposedProjectionsType = itk::VectorImage<PixelValueType, Dimension>;
  using MeasuredProjectionsType = itk::VectorImage<PixelValueType, Dimension>;

  using IncidentSpectrumImageType = itk::Image<PixelValueType, Dimension>;


  // Read all inputs
  auto incidentSpectrumReader = itk::ImageFileReader<IncidentSpectrumImageType>::New();
  incidentSpectrumReader->SetFileName(argv[1]);
  incidentSpectrumReader->Update();

  auto detectorResponseReader = itk::ImageFileReader<itk::Image<PixelValueType, Dimension - 1>>::New();
  detectorResponseReader->SetFileName(argv[2]);
  detectorResponseReader->Update();

  auto materialAttenuationsReader = itk::ImageFileReader<itk::Image<PixelValueType, Dimension - 1>>::New();
  materialAttenuationsReader->SetFileName(argv[3]);
  materialAttenuationsReader->Update();

#if FAST_TESTS_NO_CHECKS
  constexpr unsigned int NumberOfProjectionImages = 1;
#else
  constexpr unsigned int NumberOfProjectionImages = 64;
#endif

  // Constant image source for the analytical projections calculation

  auto projectionsSource = rtk::ConstantImageSource<OutputImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(projectionsSource, ConstantImageSource, ImageSource);

  auto origin = itk::MakePoint(-255., -0.5, -255.);
#if FAST_TESTS_NO_CHECKS
  auto spacing = itk::MakeVector(504., 504., 504.);
  auto size = itk::MakeSize(2, 1, NumberOfProjectionImages);
#else
  auto spacing = itk::MakeVector(8., 1., 1.);
  auto size = itk::MakeSize(64, 1, NumberOfProjectionImages);
#endif
  projectionsSource->SetOrigin(origin);
  projectionsSource->SetSpacing(spacing);
  projectionsSource->SetSize(size);
  projectionsSource->SetConstant(0.);

  // Initialize the multi-materials projections
  auto decomposed = DecomposedProjectionsType::New();
  decomposed->SetVectorLength(3);
  decomposed->SetOrigin(origin);
  decomposed->SetSpacing(spacing);
  DecomposedProjectionsType::RegionType region;
  DecomposedProjectionsType::IndexType  index{};
  region.SetSize(size);
  region.SetIndex(index);
  decomposed->SetRegions(region);
  decomposed->Allocate();

  // Geometry object
  auto geometry = rtk::ThreeDCircularProjectionGeometry::New();
  for (unsigned int noProj = 0; noProj < NumberOfProjectionImages; noProj++)
    geometry->AddProjection(600., 1200., noProj * 360. / NumberOfProjectionImages);

  // Generate 3 phantoms, one per material
  using REIType = rtk::RayEllipsoidIntersectionImageFilter<OutputImageType, OutputImageType>;
  REIType::Pointer rei;
  rei = REIType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(rei, RayEllipsoidIntersectionImageFilter, RayConvexIntersectionImageFilter);

  for (unsigned int material = 0; material < 3; material++)
  {
    auto semiprincipalaxis = itk::MakeVector(10., 10., 10.);
    auto center = itk::MakePoint(15., 0., 15.);
    rei->SetAngle(0.);
    if (material == 2) // water
      rei->SetDensity(1.);
    else // iodine and gadolinium
      rei->SetDensity(0.01);
    rei->SetCenter(center);
    rei->SetAxis(semiprincipalaxis);

    // Compute analytical projections through them
    rei->SetInput(projectionsSource->GetOutput());
    rei->SetGeometry(geometry);
    TRY_AND_EXIT_ON_ITK_EXCEPTION(rei->Update());

    // Merge these projections into the multi-material projections image
    itk::ImageRegionConstIterator<OutputImageType> inIt(rei->GetOutput(), rei->GetOutput()->GetLargestPossibleRegion());
    itk::ImageRegionIterator<DecomposedProjectionsType> outIt(decomposed, decomposed->GetLargestPossibleRegion());
    outIt.GoToBegin();
    while (!outIt.IsAtEnd())
    {
      itk::VariableLengthVector<PixelValueType> vector = outIt.Get();
      vector[material] = inIt.Get();
      outIt.Set(vector);
      ++inIt;
      ++outIt;
    }
  }

  // Generate a set of zero-filled photon count projections
  auto measuredProjections = MeasuredProjectionsType::New();
  measuredProjections->CopyInformation(decomposed);
  measuredProjections->SetVectorLength(6);
  measuredProjections->SetRegions(region);
  measuredProjections->Allocate();

  // Generate the thresholds vector
  itk::VariableLengthVector<unsigned int> thresholds;
  thresholds.SetSize(7);
  thresholds[0] = 25;
  thresholds[1] = 40;
  thresholds[2] = 55;
  thresholds[3] = 70;
  thresholds[4] = 85;
  thresholds[5] = 100;
  thresholds[6] = 180;

  // Apply the forward model to the multi-material projections
  using ForwardModelType =
    rtk::SpectralForwardModelImageFilter<DecomposedProjectionsType, MeasuredProjectionsType, IncidentSpectrumImageType>;
  auto forward = ForwardModelType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(forward, SpectralForwardModelImageFilter, InPlaceImageFilter);

  forward->SetInputDecomposedProjections(decomposed);
  forward->SetInputMeasuredProjections(measuredProjections);
  forward->SetInputIncidentSpectrum(incidentSpectrumReader->GetOutput());
  forward->SetDetectorResponse(detectorResponseReader->GetOutput());
  forward->SetMaterialAttenuations(materialAttenuationsReader->GetOutput());
  forward->SetThresholds(thresholds);
  const ForwardModelType::ThresholdsType expectedThresholds(thresholds);
  ITK_TEST_SET_GET_VALUE(expectedThresholds, forward->GetThresholds());

  // The numbers of spectral bins, materials and energies are recomputed from the inputs
  constexpr unsigned int numberOfSpectralBins = 6;
  forward->SetNumberOfSpectralBins(numberOfSpectralBins);
  ITK_TEST_SET_GET_VALUE(numberOfSpectralBins, forward->GetNumberOfSpectralBins());
  constexpr unsigned int numberOfMaterials = 3;
  forward->SetNumberOfMaterials(numberOfMaterials);
  ITK_TEST_SET_GET_VALUE(numberOfMaterials, forward->GetNumberOfMaterials());
  const unsigned int numberOfEnergies = incidentSpectrumReader->GetOutput()->GetLargestPossibleRegion().GetSize(0);
  forward->SetNumberOfEnergies(numberOfEnergies);
  ITK_TEST_SET_GET_VALUE(numberOfEnergies, forward->GetNumberOfEnergies());
  constexpr bool computeVariances = false;
  forward->SetComputeVariances(computeVariances);
  ITK_TEST_SET_GET_VALUE(computeVariances, forward->GetComputeVariances());
  constexpr bool computeCramerRaoLowerBound = false;
  forward->SetComputeCramerRaoLowerBound(computeCramerRaoLowerBound);
  ITK_TEST_SET_GET_VALUE(computeCramerRaoLowerBound, forward->GetComputeCramerRaoLowerBound());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(forward->Update())

  // Generate a set of decomposed projections as input for the simplex
  auto initialDecomposedProjections = DecomposedProjectionsType::New();
  initialDecomposedProjections->CopyInformation(decomposed);
  initialDecomposedProjections->SetRegions(region);
  initialDecomposedProjections->SetVectorLength(3);
  initialDecomposedProjections->Allocate();
  DecomposedProjectionsType::PixelType initPixel;
  initPixel.SetSize(3);
  initPixel[0] = 0.1;
  initPixel[1] = 0.1;
  initPixel[2] = 10;
  initialDecomposedProjections->FillBuffer(initPixel);

  // Create and set the simplex filter to perform the decomposition
  auto simplex = rtk::SimplexSpectralProjectionsDecompositionImageFilter<DecomposedProjectionsType,
                                                                         MeasuredProjectionsType,
                                                                         IncidentSpectrumImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(simplex, SimplexSpectralProjectionsDecompositionImageFilter, ImageToImageFilter);

  simplex->SetInputDecomposedProjections(initialDecomposedProjections);
  simplex->SetInputMeasuredProjections(forward->GetOutput());
  simplex->SetInputIncidentSpectrum(incidentSpectrumReader->GetOutput());
  simplex->SetDetectorResponse(detectorResponseReader->GetOutput());
  simplex->SetMaterialAttenuations(materialAttenuationsReader->GetOutput());
  simplex->SetThresholds(thresholds);
  ITK_TEST_SET_GET_VALUE(expectedThresholds, simplex->GetThresholds());
  constexpr unsigned int numberOfIterations = 10000;
  simplex->SetNumberOfIterations(numberOfIterations);
  ITK_TEST_SET_GET_VALUE(numberOfIterations, simplex->GetNumberOfIterations());
  simplex->SetNumberOfSpectralBins(numberOfSpectralBins);
  ITK_TEST_SET_GET_VALUE(numberOfSpectralBins, simplex->GetNumberOfSpectralBins());
  simplex->SetNumberOfMaterials(numberOfMaterials);
  ITK_TEST_SET_GET_VALUE(numberOfMaterials, simplex->GetNumberOfMaterials());
  simplex->SetNumberOfEnergies(numberOfEnergies);
  ITK_TEST_SET_GET_VALUE(numberOfEnergies, simplex->GetNumberOfEnergies());
  constexpr bool optimizeWithRestarts = false;
  simplex->SetOptimizeWithRestarts(optimizeWithRestarts);
  ITK_TEST_SET_GET_VALUE(optimizeWithRestarts, simplex->GetOptimizeWithRestarts());
  constexpr bool outputInverseCramerRaoLowerBound = false;
  simplex->SetOutputInverseCramerRaoLowerBound(outputInverseCramerRaoLowerBound);
  ITK_TEST_SET_GET_VALUE(outputInverseCramerRaoLowerBound, simplex->GetOutputInverseCramerRaoLowerBound());
  constexpr bool outputFischerMatrix = false;
  simplex->SetOutputFischerMatrix(outputFischerMatrix);
  ITK_TEST_SET_GET_VALUE(outputFischerMatrix, simplex->GetOutputFischerMatrix());
  constexpr bool logTransformEachBin = false;
  simplex->SetLogTransformEachBin(logTransformEachBin);
  ITK_TEST_SET_GET_VALUE(logTransformEachBin, simplex->GetLogTransformEachBin());

  std::cout << "\n\n****** Case 1: User-provided initial values ******" << std::endl;

  TRY_AND_EXIT_ON_ITK_EXCEPTION(simplex->Update())
  CheckVectorImageQuality<DecomposedProjectionsType>(simplex->GetOutput(), decomposed, 0.0001, 15, 2.0);

  std::cout << "\n\n****** Case 2: Heuristically-determined initial values ******" << std::endl;

  simplex->SetGuessInitialization(true);
  ITK_TEST_SET_GET_VALUE(true, simplex->GetGuessInitialization());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(simplex->Update())
  CheckVectorImageQuality<DecomposedProjectionsType>(simplex->GetOutput(), decomposed, 0.0001, 15, 2.0);

  std::cout << "\n\n****** Case 3: Fixed-length vector image inputs ******" << std::endl;

  // measuredProjections has been consumed by forward, which is InPlace. Reallocate it
  measuredProjections->SetRegions(region);
  measuredProjections->Allocate();

  // Cast to fixed length vector, set forward and update
  using CastDecomposedProjectionsFilterType =
    itk::CastImageFilter<DecomposedProjectionsType, itk::Image<itk::Vector<PixelValueType, 3>, Dimension>>;
  auto castDecomposedProjections = CastDecomposedProjectionsFilterType::New();
  castDecomposedProjections->SetInput(decomposed);
  forward->SetInputDecomposedProjections(castDecomposedProjections->GetOutput());

  using CastMeasuredProjectionFilterType =
    itk::CastImageFilter<MeasuredProjectionsType, itk::Image<itk::Vector<PixelValueType, 6>, Dimension>>;
  auto castMeasuredProjections = CastMeasuredProjectionFilterType::New();
  castMeasuredProjections->SetInput(measuredProjections);
  forward->SetInputMeasuredProjections(castMeasuredProjections->GetOutput());

  TRY_AND_EXIT_ON_ITK_EXCEPTION(forward->Update())

  // Cast to fixed length vector, set simplex and update
  auto castDecomposedProjections2 = CastDecomposedProjectionsFilterType::New();
  castDecomposedProjections2->SetInput(initialDecomposedProjections);
  simplex->SetInputDecomposedProjections(castDecomposedProjections2->GetOutput());

  auto castMeasuredProjections2 = CastMeasuredProjectionFilterType::New();
  castMeasuredProjections2->SetInput(forward->GetOutput());
  simplex->SetInputMeasuredProjections(castMeasuredProjections2->GetOutput());

  TRY_AND_EXIT_ON_ITK_EXCEPTION(simplex->Update())

  CheckVectorImageQuality<DecomposedProjectionsType>(simplex->GetOutput(), decomposed, 0.0001, 15, 2.0);

#ifndef ITK_FUTURE_LEGACY_REMOVE
  std::cout << "\n\n****** Case 4: Legacy VectorImage type for incident spectrum ******" << std::endl;

  auto vectorSpectrumReader = itk::ImageFileReader<itk::VectorImage<PixelValueType, Dimension - 1>>::New();
  vectorSpectrumReader->SetFileName(argv[4]);
  vectorSpectrumReader->Update();
  forward->SetInputIncidentSpectrum(vectorSpectrumReader->GetOutput());
  simplex->SetInputIncidentSpectrum(vectorSpectrumReader->GetOutput());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(simplex->Update())
  CheckVectorImageQuality<DecomposedProjectionsType>(simplex->GetOutput(), decomposed, 0.0001, 15, 2.0);
#endif

  std::cout << "\n\nTest PASSED! " << std::endl;
  return EXIT_SUCCESS;
}
