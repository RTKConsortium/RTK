#include "rtkTestConfiguration.h"
#include "rtkCudaCropImageFilter.h"

#include <itkTestingMacros.h>

/**
 * \file rtkcroptest.cxx
 * \brief Functional test for the classes performing crop filtering
 * \author Julien Jomier
 */
int
rtkcroptest(int, char *[])
{
  constexpr unsigned int Dimension = 3;
  using ImageType = itk::CudaImage<float, Dimension>;

  auto image = ImageType::New();
  image->SetRegions(itk::MakeSize(50, 50, 50));
  image->Allocate();
  image->FillBuffer(12.3);

  auto crop = rtk::CudaCropImageFilter::New();
  ITK_EXERCISE_BASIC_OBJECT_METHODS(crop, CudaCropImageFilter, CropImageFilter);
  crop->SetInput(image);
  crop->SetLowerBoundaryCropSize(itk::MakeSize(1, 1, 1));
  crop->SetUpperBoundaryCropSize(itk::MakeSize(10, 10, 10));

  try
  {
    crop->Update();
  }
  catch (itk::ExceptionObject & err)
  {
    std::cerr << err << std::endl;
    exit(EXIT_FAILURE);
  }

  ImageType::IndexType index;
  index.Fill(2);

  if (std::abs(crop->GetOutput()->GetPixel(index) - 12.3) > 0.0001)
  {
    std::cout << "Output should be 12.3. Value Computed = " << crop->GetOutput()->GetPixel(index) << std::endl;
    return EXIT_FAILURE;
  }

  std::cout << "Done!" << std::endl;
  std::cout << "\n\nTest PASSED! " << std::endl;

  return EXIT_SUCCESS;
}
