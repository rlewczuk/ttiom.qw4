// SPDX-License-Identifier: Apache-2.0

#include "test_paths.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace ttiom::test {

std::filesystem::path require_path(std::string_view name) {
    const std::string option{name};
    const char* value = std::getenv(option.c_str());
    if (value == nullptr || *value == '\0') {
        throw std::runtime_error(option + " is not set; see README \"Path options\"");
    }
    return value;
}

std::filesystem::path require_dir_or_skip(std::string_view name, std::string_view subdir) {
    const std::filesystem::path dir = require_path(name) / subdir;
    if (!std::filesystem::is_directory(dir)) {
        std::cerr << "skipped: no " << dir.string() << '\n';
        std::exit(77);  // NOLINT(concurrency-mt-unsafe): before any thread
    }
    return dir;
}

}  // namespace ttiom::test
