// SPDX-License-Identifier: Apache-2.0

// Private test seam for DEVEXP: forces HotExpertFfn's 32-row write_picks() onto the scan (variant 0) without
// changing any public header.

#pragma once

namespace ttiom::devexp::testing {

class ScopedForceScan {
public:
    ScopedForceScan();
    ScopedForceScan(const ScopedForceScan&) = delete;
    ScopedForceScan& operator=(const ScopedForceScan&) = delete;
    ~ScopedForceScan();
};

bool force_scan_enabled();

}  // namespace ttiom::devexp::testing
