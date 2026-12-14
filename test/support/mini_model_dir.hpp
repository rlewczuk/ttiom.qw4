// SPDX-License-Identifier: Apache-2.0

#pragma once

// The mini Model Directory of the ctest fixture convert_mini_dir (its build directory, TTIOM_CONVERT_MINI_DIR in the
// test target): its shape and file roles. Header only; the target links libttiom.

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

#include "ttiom/loader/model_dir.hpp"

namespace ttiom::test::mini {

inline nlohmann::json read_json(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error(path.string() + ": cannot open; run the convert_mini_dir test");
    }
    return nlohmann::json::parse(f);
}

// mini: the fixture's directory (TTIOM_CONVERT_MINI_DIR); the Model Directory is mini / "model".
inline ModelShape shape(const std::filesystem::path& mini) {
    const nlohmann::json s = read_json(mini / "model_shape.json");
    return {
        .layers = s["layers"].get<int>(),
        .experts = s["experts"].get<int>(),
        .hidden = s["hidden"].get<std::uint32_t>(),
        .intermediate = s["intermediate"].get<std::uint32_t>()};
}

// File roles with the mini directory's shape.
inline ModelFiles files(const std::filesystem::path& mini) {
    return {
        .required = {FileRole::device_pack, FileRole::coded_pack, FileRole::engram, FileRole::usage_profile},
        .optional = {FileRole::coded_pack_bfp8},
        .shape = shape(mini)};
}

}  // namespace ttiom::test::mini
