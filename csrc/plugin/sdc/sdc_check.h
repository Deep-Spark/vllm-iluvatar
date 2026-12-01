// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>

namespace ixsdc {

// An empty result is a pass. A mismatch contains the first faulty element.
// Runtime failures throw instead of being reported as data corruption.
std::string check_fit500(int device, unsigned sources, const char* expected_pci);

}  // namespace ixsdc
