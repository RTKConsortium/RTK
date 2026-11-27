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

#ifndef rtkIOFactories_h
#define rtkIOFactories_h

#include "RTKExport.h"
#include <itkConfigure.h>

#ifndef ITK_FUTURE_LEGACY_REMOVE
namespace rtk
{

/** Register all rtk IO factories.
 *
 * \deprecated RTK no longer calls this function. The RTK IO factories are
 * registered at program start by include(${ITK_USE_FILE}) with ITK 5 or by
 * itk_generate_factory_registration() and linking ITK::ITKImageIO with ITK 6.
 * Calling it while other threads create ITK objects is not thread safe. */
void RTK_EXPORT
RegisterIOFactories();

} // namespace rtk
#endif

#endif
