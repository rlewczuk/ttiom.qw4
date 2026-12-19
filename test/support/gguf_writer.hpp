// SPDX-License-Identifier: Apache-2.0

// Minimal in-process GGUF v3 writer for synthetic unit tests (keeps disk writes tiny).

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ttiom/loader/gguf.hpp"

namespace ttiom::test {

class GgufWriter {
public:
    void set_alignment(std::uint32_t alignment) {
        alignment_ = alignment;
        emit_alignment_ = true;
    }

    void add_string(std::string key, std::string value) {
        std::vector<std::byte> raw;
        append_string(raw, value);
        kvs_.push_back({std::move(key), gguf::ValueType::STRING, std::move(raw)});
    }

    void add_u16(std::string key, std::uint16_t value) { add_scalar(std::move(key), gguf::ValueType::UINT16, value); }

    void add_u32(std::string key, std::uint32_t value) { add_scalar(std::move(key), gguf::ValueType::UINT32, value); }

    void add_i32(std::string key, std::int32_t value) { add_scalar(std::move(key), gguf::ValueType::INT32, value); }

    void add_f32(std::string key, float value) { add_scalar(std::move(key), gguf::ValueType::FLOAT32, value); }

    void add_bool(std::string key, bool value) {
        add_scalar(std::move(key), gguf::ValueType::BOOL, static_cast<std::uint8_t>(value ? 1U : 0U));
    }

    void add_array_u32(std::string key, const std::vector<std::uint32_t>& values) {
        add_array(std::move(key), gguf::ValueType::UINT32, values);
    }

    void add_array_i32(std::string key, const std::vector<std::int32_t>& values) {
        add_array(std::move(key), gguf::ValueType::INT32, values);
    }

    void add_array_f32(std::string key, const std::vector<float>& values) {
        add_array(std::move(key), gguf::ValueType::FLOAT32, values);
    }

    void add_array_bool(std::string key, const std::vector<bool>& values) {
        std::vector<std::uint8_t> raw_vals;
        raw_vals.reserve(values.size());
        for (const bool v : values) {
            raw_vals.push_back(static_cast<std::uint8_t>(v ? 1U : 0U));
        }
        add_array(std::move(key), gguf::ValueType::BOOL, raw_vals);
    }

    void add_array_u64(std::string key, const std::vector<std::uint64_t>& values) {
        add_array(std::move(key), gguf::ValueType::UINT64, values);
    }

    void add_array_string(std::string key, const std::vector<std::string>& values) {
        std::vector<std::byte> raw;
        append_val<std::uint32_t>(raw, static_cast<std::uint32_t>(gguf::ValueType::STRING));
        append_val<std::uint64_t>(raw, values.size());
        for (const std::string& s : values) {
            append_string(raw, s);
        }
        kvs_.push_back({std::move(key), gguf::ValueType::ARRAY, std::move(raw)});
    }

    void add_tensor(
        std::string name, gguf::Type type, std::vector<std::uint64_t> ne, std::vector<std::byte> payload = {}) {
        const auto tr = gguf::traits(type);
        std::uint64_t elems = 1;
        for (std::uint64_t n : ne) {
            elems *= n;
        }
        const std::uint64_t expected_bytes = (elems / tr.block_elems) * tr.block_bytes;
        if (payload.empty()) {
            payload.resize(expected_bytes);
            for (std::size_t i = 0; i < payload.size(); ++i) {
                payload[i] = static_cast<std::byte>((i * 131U + 17U) & 0xFFU);
            }
        } else if (payload.size() != expected_bytes) {
            throw std::invalid_argument("GgufWriter: payload size mismatch for " + name);
        }
        tensors_.push_back({std::move(name), type, std::move(ne), expected_bytes, std::move(payload), false});
    }

    // Declares a tensor whose bytes are left as a sparse hole at write() (zero payload RAM and disk blocks).
    void add_sparse_tensor(std::string name, gguf::Type type, std::vector<std::uint64_t> ne) {
        const auto tr = gguf::traits(type);
        std::uint64_t elems = 1;
        for (std::uint64_t n : ne) {
            elems *= n;
        }
        const std::uint64_t expected_bytes = (elems / tr.block_elems) * tr.block_bytes;
        tensors_.push_back({std::move(name), type, std::move(ne), expected_bytes, {}, true});
    }

    void write(const std::filesystem::path& path, bool pad_end = false, bool pad_empty_header = true) const {
        std::vector<std::byte> out;
        out.reserve(4096);
        append_bytes(out, "GGUF", 4);
        append_val<std::uint32_t>(out, 3);
        append_val<std::uint64_t>(out, tensors_.size());
        const std::uint64_t n_kv = kvs_.size() + (emit_alignment_ ? 1U : 0U);
        append_val<std::uint64_t>(out, n_kv);

        if (emit_alignment_) {
            append_string(out, "general.alignment");
            append_val<std::uint32_t>(out, static_cast<std::uint32_t>(gguf::ValueType::UINT32));
            append_val<std::uint32_t>(out, alignment_);
        }
        for (const auto& kv : kvs_) {
            append_string(out, kv.key);
            append_val<std::uint32_t>(out, static_cast<std::uint32_t>(kv.type));
            out.insert(out.end(), kv.raw.begin(), kv.raw.end());
        }

        std::uint64_t rel_offset = 0;
        for (const auto& t : tensors_) {
            append_string(out, t.name);
            append_val<std::uint32_t>(out, static_cast<std::uint32_t>(t.ne.size()));
            for (std::uint64_t n : t.ne) {
                append_val<std::uint64_t>(out, n);
            }
            append_val<std::uint32_t>(out, static_cast<std::uint32_t>(t.type));
            append_val<std::uint64_t>(out, rel_offset);
            rel_offset += round_up(t.byte_size, alignment_);
        }

        if (!tensors_.empty() || pad_empty_header) {
            pad_to(out, round_up(out.size(), alignment_));
        }
        const bool any_sparse = std::any_of(tensors_.begin(), tensors_.end(), [](const Tensor& t) { return t.sparse; });
        std::uint64_t final_size = out.size();
        if (!any_sparse) {
            for (std::size_t i = 0; i < tensors_.size(); ++i) {
                const auto& t = tensors_[i];
                out.insert(out.end(), t.payload.begin(), t.payload.end());
                if (pad_end || i + 1 < tensors_.size()) {
                    pad_to(out, round_up(out.size(), alignment_));
                }
            }
            final_size = out.size();
        } else {
            final_size = out.size() + rel_offset;
        }

        std::filesystem::create_directories(path.parent_path());
        {
            std::ofstream f(path, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
            if (any_sparse) {
                std::uint64_t off = out.size();
                for (const auto& t : tensors_) {
                    if (!t.sparse && !t.payload.empty()) {
                        f.seekp(static_cast<std::streamoff>(off));
                        f.write(
                            reinterpret_cast<const char*>(t.payload.data()),
                            static_cast<std::streamsize>(t.payload.size()));
                    }
                    off += round_up(t.byte_size, alignment_);
                }
            }
            if (!f) {
                throw std::runtime_error("GgufWriter: failed to write " + path.string());
            }
        }
        if (any_sparse) {
            std::filesystem::resize_file(path, final_size);
        }
    }

private:
    struct Kv {
        std::string key;
        gguf::ValueType type;
        std::vector<std::byte> raw;
    };
    struct Tensor {
        std::string name;
        gguf::Type type;
        std::vector<std::uint64_t> ne;
        std::uint64_t byte_size = 0;
        std::vector<std::byte> payload;
        bool sparse = false;
    };

    template <class T>
    void add_scalar(std::string key, gguf::ValueType type, T value) {
        std::vector<std::byte> raw;
        append_val<T>(raw, value);
        kvs_.push_back({std::move(key), type, std::move(raw)});
    }

    template <class T>
    void add_array(std::string key, gguf::ValueType elem_type, const std::vector<T>& values) {
        std::vector<std::byte> raw;
        append_val<std::uint32_t>(raw, static_cast<std::uint32_t>(elem_type));
        append_val<std::uint64_t>(raw, values.size());
        for (const T& v : values) {
            append_val<T>(raw, v);
        }
        kvs_.push_back({std::move(key), gguf::ValueType::ARRAY, std::move(raw)});
    }

    template <class T>
    static void append_val(std::vector<std::byte>& out, T value) {
        const std::size_t old = out.size();
        out.resize(old + sizeof(T));
        std::memcpy(out.data() + old, &value, sizeof(T));
    }

    static void append_bytes(std::vector<std::byte>& out, const void* src, std::size_t n) {
        const std::size_t old = out.size();
        out.resize(old + n);
        std::memcpy(out.data() + old, src, n);
    }

    static void append_string(std::vector<std::byte>& out, const std::string& s) {
        append_val<std::uint64_t>(out, s.size());
        append_bytes(out, s.data(), s.size());
    }

    static std::uint64_t round_up(std::uint64_t x, std::uint32_t a) { return (x + a - 1) / a * a; }

    static void pad_to(std::vector<std::byte>& out, std::size_t target) {
        if (target > out.size()) {
            out.resize(target, std::byte{0});
        }
    }

    std::uint32_t alignment_ = 32;
    bool emit_alignment_ = false;
    std::vector<Kv> kvs_;
    std::vector<Tensor> tensors_;
};

}  // namespace ttiom::test
