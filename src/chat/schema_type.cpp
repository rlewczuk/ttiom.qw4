// SPDX-License-Identifier: Apache-2.0

#include "chat/schema_type.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

#include "chat/python_json.hpp"

namespace ttiom::chat {
namespace {

// str.lower() as far as a kind can tell: no non-ASCII capital lowers to one of the kinds' ASCII letters.
std::string lower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return s;
}

// Python's str(item) of a JSON value: True/False, None, digits, float repr; containers as their JSON (never a kind).
std::string py_str(const ordered_json& v) {
    if (v.is_string()) {
        return v.get<std::string>();
    }
    if (v.is_boolean()) {
        return v.get<bool>() ? "True" : "False";
    }
    if (v.is_null()) {
        return "None";
    }
    return detail::to_json(v);
}

bool is_int(const ordered_json& v) { return v.is_number_integer(); }  // nlohmann: never a bool

}  // namespace

std::optional<std::string> schema_type(const ordered_json& root) {
    // Iterative DFS over anyOf/oneOf so deeply nested unions do not overflow the stack (e.g. under ASan).
    // At the root, "" and "null" are returned as-is; inside anyOf/oneOf they are skipped.
    std::vector<const ordered_json*> stack{&root};
    bool in_union = false;
    while (!stack.empty()) {
        const ordered_json& schema = *stack.back();
        stack.pop_back();
        if (!schema.is_object()) {
            continue;
        }
        auto accept = [&](std::optional<std::string> t) -> std::optional<std::string> {
            if (!in_union || (t && !t->empty() && *t != "null")) {
                return t;
            }
            return std::nullopt;
        };
        if (const auto t = schema.find("type"); t != schema.end()) {
            if (t->is_string()) {
                if (auto r = accept(lower(t->get<std::string>()))) {
                    return r;
                }
                continue;
            }
            if (t->is_array()) {
                std::string result = "null";
                for (const auto& item : *t) {
                    if (!(item.is_string() && item.get<std::string>() == "null")) {
                        result = lower(py_str(item));
                        break;
                    }
                }
                if (auto r = accept(std::move(result))) {
                    return r;
                }
                continue;
            }
        }
        bool pushed_union = false;
        for (const char* union_key : {"anyOf", "oneOf"}) {
            const auto choices = schema.find(union_key);
            if (choices != schema.end() && choices->is_array()) {
                in_union = true;
                for (std::size_t i = choices->size(); i > 0; --i) {
                    stack.push_back(&(*choices)[i - 1]);
                }
                pushed_union = true;
                break;
            }
        }
        if (pushed_union) {
            continue;
        }
        if (schema.contains("properties")) {
            return "object";
        }
        if (schema.contains("items")) {
            return "array";
        }
        if (const auto e = schema.find("enum"); e != schema.end() && e->is_array()) {
            bool any = false, all_str = true, all_bool = true, all_int = true, all_num = true;
            for (const auto& item : *e) {
                if (item.is_null()) {
                    continue;
                }
                any = true;
                all_str = all_str && item.is_string();
                all_bool = all_bool && item.is_boolean();
                all_int = all_int && is_int(item);
                all_num = all_num && item.is_number();
            }
            std::optional<std::string> result;
            if (!any) {
                result = "null";
            } else if (all_str) {
                result = "string";
            } else if (all_bool) {
                result = "boolean";
            } else if (all_int) {
                result = "integer";
            } else if (all_num) {
                result = "number";
            }
            if (auto r = accept(std::move(result))) {
                return r;
            }
        }
    }
    return std::nullopt;
}

std::string decode_value(const std::optional<std::string>& kind, std::string_view raw) {
    const std::string as_raw = detail::to_json(ordered_json(std::string(raw)));
    if (kind == "string") {
        return as_raw;
    }
    const auto v = detail::json_loads(raw);
    if (!v) {
        return as_raw;
    }
    using T = detail::PyType;
    const auto fits = [&](T t) { return v->type == t ? v->json : as_raw; };
    if (!kind) {
        return v->json;
    }
    if (*kind == "integer") {
        if (v->type == T::floating && std::isfinite(v->real) && v->real == std::trunc(v->real)) {
            char buf[400];  // int(value): the exact digits of an integral double (at most 309)
            std::snprintf(buf, sizeof buf, "%.0f", v->real == 0 ? 0.0 : v->real);
            return buf;
        }
        return fits(T::integer);
    }
    if (*kind == "number") {
        return v->type == T::integer || v->type == T::floating ? v->json : as_raw;
    }
    if (*kind == "boolean") {
        return fits(T::boolean);
    }
    if (*kind == "object") {
        return fits(T::dict);
    }
    if (*kind == "array") {
        return fits(T::list);
    }
    if (*kind == "null") {
        return fits(T::none);
    }
    return v->json;
}

}  // namespace ttiom::chat
