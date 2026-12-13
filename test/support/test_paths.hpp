// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <string_view>

namespace ttiom::test {

// The path option `name` (e.g. "TTIOM_MODEL_DIR") from the environment, which
// ctest fills from the CMake cache. Throws std::runtime_error naming the option
// when it is unset or empty. The path is not checked to exist.
std::filesystem::path require_path(std::string_view name);

// `require_path(name) / subdir` if it is a directory; otherwise prints
// "skipped: no <dir>\n" to stderr and exits 77 (ctest's SKIP_RETURN_CODE).
// Call before opening any device or spawning threads.
std::filesystem::path require_dir_or_skip(std::string_view name, std::string_view subdir);

}  // namespace ttiom::test
