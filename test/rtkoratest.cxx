#include "rtkTest.h"
#include "rtkMacro.h"
#include "rtkMaskCollimationImageFilter.h"
#include "rtkOraGeometryReader.h"
#include "rtkProjectionsReader.h"
#include "rtkThreeDCircularProjectionGeometryXMLFile.h"

#include <itkRegularExpressionSeriesFileNames.h>
#include <itkTestingMacros.h>

/**
 * \file rtkoratest.cxx
 *
 * \brief Functional tests for classes managing Ora data (radART / medPhoton)
 *
 * This test reads and verifies the geometry from an ora projection.
 *
 * \author Simon Rit
 */

int
rtkoratest(int argc, char * argv[])
{
  if (argc < 5)
  {
    std::cerr << "Usage: " << std::endl;
    std::cerr << argv[0] << "oraGeometry.xml refGeometry.xml"
              << " oraGeometry_yawtilt.xml refGeometry_yawtilt.xml"
              << " oraGeometry_yaw.xml refGeometry_yaw.xml"
              << " refGeometry_optitrack.xml"
              << " reference.mha" << std::endl;
    return EXIT_FAILURE;
  }

  std::cout << "Testing geometry..." << std::endl;

  // Ora geometry
  std::vector<std::string> filenames;
  filenames.emplace_back(argv[1]);
  rtk::OraGeometryReader::Pointer geoTargReader;
  geoTargReader = rtk::OraGeometryReader::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(geoTargReader, OraGeometryReader, LightProcessObject);
  geoTargReader->SetProjectionsFileNames(filenames);
  const rtk::OraGeometryReader::MarginVectorType collimationMargin(0.);
  geoTargReader->SetCollimationMargin(collimationMargin);
  ITK_TEST_SET_GET_VALUE(collimationMargin, geoTargReader->GetCollimationMargin());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(geoTargReader->UpdateOutputData());

  // Reference geometry
  rtk::ThreeDCircularProjectionGeometryXMLFileReader::Pointer geoRefReader;
  geoRefReader = rtk::ThreeDCircularProjectionGeometryXMLFileReader::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(geoRefReader, ThreeDCircularProjectionGeometryXMLFileReader, LightProcessObject);
  geoRefReader->SetFilename(argv[2]);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(geoRefReader->GenerateOutputInformation())
  ITK_TEST_EXPECT_TRUE(geoRefReader->GetModifiableGeometry() == geoRefReader->GetOutputObject());

  // Check geometries
  CheckGeometries(geoTargReader->GetGeometry(), geoRefReader->GetOutputObject());

  std::cout << "Testing geometry with tilt and yaw..." << std::endl;

  // Ora geometry
  std::vector<std::string> filenames_yawtilt;
  filenames_yawtilt.emplace_back(argv[3]);
  rtk::OraGeometryReader::Pointer geoTargReader_yawtilt;
  geoTargReader_yawtilt = rtk::OraGeometryReader::New();
  geoTargReader_yawtilt->SetProjectionsFileNames(filenames_yawtilt);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(geoTargReader_yawtilt->UpdateOutputData());

  // Reference geometry
  geoRefReader = rtk::ThreeDCircularProjectionGeometryXMLFileReader::New();
  geoRefReader->SetFilename(argv[4]);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(geoRefReader->GenerateOutputInformation())

  // Check geometries
  CheckGeometries(geoTargReader_yawtilt->GetGeometry(), geoRefReader->GetOutputObject());

  std::cout << "Testing geometry with optitrack..." << std::endl;

  // Ora geometry
  std::vector<std::string> filenames_opti;
  filenames_opti.emplace_back(argv[3]);
  rtk::OraGeometryReader::Pointer geoTargReader_opti;
  geoTargReader_opti = rtk::OraGeometryReader::New();
  geoTargReader_opti->SetProjectionsFileNames(filenames_opti);
  constexpr int optiTrackObjectID = 2;
  geoTargReader_opti->SetOptiTrackObjectID(optiTrackObjectID);
  ITK_TEST_SET_GET_VALUE(optiTrackObjectID, geoTargReader_opti->GetOptiTrackObjectID());
  TRY_AND_EXIT_ON_ITK_EXCEPTION(geoTargReader_opti->UpdateOutputData());

  // Reference geometry
  geoRefReader = rtk::ThreeDCircularProjectionGeometryXMLFileReader::New();
  geoRefReader->SetFilename(argv[5]);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(geoRefReader->GenerateOutputInformation())

  // Check geometries
  CheckGeometries(geoTargReader_opti->GetGeometry(), geoRefReader->GetOutputObject());

  // ******* COMPARING projections *******
  std::cout << "Testing attenuation conversion..." << std::endl;

  constexpr unsigned int Dimension = 3;
  using ImageType = itk::Image<float, Dimension>;

  // Projections reader
  using ReaderType = rtk::ProjectionsReader<ImageType>;
  auto reader = ReaderType::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(reader, ProjectionsReader, ImageSource);
  reader->SetFileNames(filenames);
  ReaderType::OutputImageSpacingType spacing;
  spacing[0] = 1.;
  spacing[1] = 2.;
  spacing[2] = 1.;
  reader->SetSpacing(spacing);
  ITK_TEST_SET_GET_VALUE(spacing, reader->GetSpacing());
  const ReaderType::OutputImagePointType origin = itk::MakePoint(0., 0., 0.);
  reader->SetOrigin(origin);
  ITK_TEST_SET_GET_VALUE(origin, reader->GetOrigin());
  ReaderType::OutputImageDirectionType direction;
  direction.SetIdentity();
  reader->SetDirection(direction);
  ITK_TEST_SET_GET_VALUE(direction, reader->GetDirection());

  // Create projection image filter
  auto ofm = rtk::MaskCollimationImageFilter<ImageType, ImageType>::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(ofm, MaskCollimationImageFilter, InPlaceImageFilter);
  ofm->SetInput(reader->GetOutput());
  ofm->SetGeometry(geoTargReader->GetModifiableGeometry());
  ofm->SetRotationAxisIndex(1); // default value, no getter

  TRY_AND_EXIT_ON_ITK_EXCEPTION(ofm->Update());

  // Reference projections reader
  auto readerRef = ReaderType::New();
  filenames.clear();
  filenames.emplace_back(argv[6]);
  readerRef->SetFileNames(filenames);
  TRY_AND_EXIT_ON_ITK_EXCEPTION(readerRef->Update());

  // 2. Compare read projections
  CheckImageQuality<ImageType>(ofm->GetOutput(), readerRef->GetOutput(), 1.e-10, 100000, 2000.0);

  // If all succeed
  std::cout << "\n\nTest PASSED! " << std::endl;
  return EXIT_SUCCESS;
}
