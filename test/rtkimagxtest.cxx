#include "rtkTest.h"
#include "rtkImagXGeometryReader.h"
#include "rtkMacro.h"
#include "rtkProjectionsReader.h"
#include "rtkThreeDCircularProjectionGeometryXMLFile.h"

#include <itkTestingMacros.h>

/**
 * \file rtkimagxtest.cxx
 *
 * \brief Functional tests for classes managing iMagX data
 *
 * This test reads projections and the geometry of an acquisition from an
 * IBA CBCT acquisition and compares it to the expected results, which are
 * read from a baseline image in the MetaIO file format.
 *
 * \author Simon Rit
 */

int
rtkimagxtest(int argc, char * argv[])
{
  if (argc < 8)
  {
    std::cerr << "Usage: " << std::endl;
    std::cerr << argv[0]
              << "  projection.dcm calibration.xml room.xml imagX.xml geometry.xml reference.mha DCMreference.mha"
              << std::endl;
    return EXIT_FAILURE;
  }

  constexpr unsigned int Dimension = 3;
  using ImageType = itk::Image<float, Dimension>;

  // Generate projections names
  std::vector<std::string> FileNames;
  FileNames.emplace_back(argv[1]);

  // Create geometry reader
  auto imagxReader = rtk::ImagXGeometryReader<ImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(imagxReader, ImagXGeometryReader, LightProcessObject);
  imagxReader->SetProjectionsFileNames(FileNames);
  imagxReader->SetCalibrationXMLFileName(argv[2]);
  ITK_TEST_SET_GET_VALUE(std::string(argv[2]), imagxReader->GetCalibrationXMLFileName());
  imagxReader->SetRoomXMLFileName(argv[3]);
  ITK_TEST_SET_GET_VALUE(std::string(argv[3]), imagxReader->GetRoomXMLFileName());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(imagxReader->UpdateOutputData());

  // Reference geometry
  rtk::ThreeDCircularProjectionGeometryXMLFileReader::Pointer geoRefReader;
  geoRefReader = rtk::ThreeDCircularProjectionGeometryXMLFileReader::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(geoRefReader, ThreeDCircularProjectionGeometryXMLFileReader, LightProcessObject);
  geoRefReader->SetFilename(argv[5]);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(geoRefReader->GenerateOutputInformation())

  // Check geometries
  CheckGeometries(imagxReader->GetGeometry(), geoRefReader->GetOutputObject());

  std::cout << "Checking one projection in xml format..." << std::endl;

  // ImagX projections reader
  using ReaderType = rtk::ProjectionsReader<ImageType>;
  ReaderType::ShrinkFactorsType binning;
  binning.Fill(2);
  binning[2] = 1;
  ReaderType::OutputImageSizeType crop;
  crop.Fill(4);
  crop[2] = 0;
  auto reader = ReaderType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(reader, ProjectionsReader, ImageSource);
  std::vector<std::string> fileNames;
  fileNames.emplace_back(argv[4]);
  reader->SetFileNames(fileNames);
  reader->SetShrinkFactors(binning);
  ITK_TEST_SET_GET_VALUE(binning, reader->GetShrinkFactors());
  reader->SetLowerBoundaryCropSize(crop);
  ITK_TEST_SET_GET_VALUE(crop, reader->GetLowerBoundaryCropSize());
  reader->SetUpperBoundaryCropSize(crop);
  ITK_TEST_SET_GET_VALUE(crop, reader->GetUpperBoundaryCropSize());
  constexpr double nonNegativityConstraintThreshold = 20.;
  reader->SetNonNegativityConstraintThreshold(nonNegativityConstraintThreshold);
  ITK_TEST_SET_GET_VALUE(nonNegativityConstraintThreshold, reader->GetNonNegativityConstraintThreshold());
  constexpr double i0 = 0.;
  reader->SetI0(i0);
  ITK_TEST_SET_GET_VALUE(i0, reader->GetI0());
  // Default values, set to cover the accessors
  constexpr double iDark = 0.;
  reader->SetIDark(iDark);
  ITK_TEST_SET_GET_VALUE(iDark, reader->GetIDark());
  constexpr double airThreshold = 32000.;
  reader->SetAirThreshold(airThreshold);
  ITK_TEST_SET_GET_VALUE(airThreshold, reader->GetAirThreshold());
  constexpr double scatterToPrimaryRatio = 0.;
  reader->SetScatterToPrimaryRatio(scatterToPrimaryRatio);
  ITK_TEST_SET_GET_VALUE(scatterToPrimaryRatio, reader->GetScatterToPrimaryRatio());
  const ReaderType::WaterPrecorrectionVectorType waterPrecorrectionCoefficients;
  reader->SetWaterPrecorrectionCoefficients(waterPrecorrectionCoefficients);
  ITK_TEST_EXPECT_TRUE(waterPrecorrectionCoefficients == reader->GetWaterPrecorrectionCoefficients());
  ITK_TEST_SET_GET_BOOLEAN(reader, ComputeLineIntegral, true);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(reader->Update());

  // The ImageIO is created during the update, setting it again does not modify the reader
  itk::ImageIOBase::Pointer imageIO = const_cast<itk::ImageIOBase *>(reader->GetImageIO());
  ITK_TEST_EXPECT_TRUE(imageIO.IsNotNull());
  reader->SetImageIO(imageIO);
  ITK_TEST_SET_GET(imageIO, reader->GetImageIO());

  // Reference projections reader
  auto readerRef = ReaderType::New();
  fileNames.clear();
  fileNames.emplace_back(argv[6]);
  readerRef->SetFileNames(fileNames);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(readerRef->Update());

  // 2. Compare read projections
  CheckImageQuality<ImageType>(reader->GetOutput(), readerRef->GetOutput(), 1e-8, 100, 2.0);

  std::cout << std::endl << std::endl << "Checking one projection in dcm format..." << std::endl;
  fileNames.clear();
  fileNames.emplace_back(argv[1]);
  reader->SetFileNames(fileNames);
  reader->SetShrinkFactors(binning);
  reader->SetLowerBoundaryCropSize(crop);
  reader->SetUpperBoundaryCropSize(crop);
  reader->SetNonNegativityConstraintThreshold(20);
  reader->SetI0(0);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(reader->Update());

  // Reference projections reader
  fileNames.clear();
  fileNames.emplace_back(argv[7]);
  readerRef->SetFileNames(fileNames);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(readerRef->Update());

  // 2. Compare read projections
  CheckImageQuality<ImageType>(reader->GetOutput(), readerRef->GetOutput(), 1e-8, 100, 2.0);

  std::cout << "\n\nTest PASSED! " << std::endl;
  return EXIT_SUCCESS;
}
