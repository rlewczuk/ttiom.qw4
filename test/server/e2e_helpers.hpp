// SPDX-License-Identifier: Apache-2.0

#pragma once

// The end-to-end helpers of the API tests (CHAT-COMPLETIONS, RESPONSES): one request on a new connection, the
// error checks before and after headers, waiting for /health.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

#include <doctest/doctest.h>

#include "http_fixture.hpp"
#include "test_client.hpp"

namespace ttiom::test::server {

using namespace std::chrono_literals;

// JSON text nested n levels: `[` × n then `]` × n. Deep bodies stay text: a deep json value's copy would recurse.
inline std::string nest(std::size_t n) { return std::string(n, '[') + std::string(n, ']'); }

inline std::string request(
    const std::string& method, const std::string& path, const std::string& body, const std::string& extra = "") {
    return method + " " + path + " HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n" + extra +
           "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
}

// One request on a new connection. wait_close: a complete response's `closed` says whether the server closed the
// connection right after it.
inline ClientResponse roundtrip(
    std::uint16_t port, const std::string& bytes, std::chrono::duration<double> timeout = 5s, bool wait_close = false) {
    TestClient c(port);
    REQUIRE(c.connected());
    REQUIRE(c.send(bytes));
    ClientResponse r = c.read_response(slack(timeout));
    if (wait_close && r.complete && !r.closed) {
        r.closed = c.wait_closed(slack(1s)) != Closed::open;
    }
    return r;
}

// One request on a new connection that the client closes after `after`, unanswered.
inline void send_and_close(std::uint16_t port, const std::string& bytes, std::chrono::milliseconds after) {
    TestClient c(port);
    REQUIRE(c.connected());
    REQUIRE(c.send(bytes));
    std::this_thread::sleep_for(after);
}

// An error before any header: status, type, code, param, Retry-After.
inline void check_error(
    const ClientResponse& r,
    int status,
    const std::string& type,
    const std::string& code,
    const std::optional<std::string>& param,
    bool retry_after = false) {
    CAPTURE(r.raw);
    REQUIRE(r.status == status);
    CHECK(r.header("Content-Type") == "application/json");
    const nlohmann::json e = nlohmann::json::parse(r.body).at("error");
    CHECK(e["type"] == type);
    CHECK(e["code"] == code);
    CHECK(e["param"] == (param ? nlohmann::json(*param) : nlohmann::json(nullptr)));
    CHECK(e["message"].is_string());
    if (retry_after) {
        const auto ra = r.header("Retry-After");
        REQUIRE(ra);
        const int seconds = std::stoi(*ra);  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(seconds > 0);
        CHECK(seconds <= 60);
    } else {
        CHECK(!r.header("Retry-After"));
    }
}

// After the headers, non-streaming: 200 chunked, then the connection closed with no complete body.
inline void check_abort(const ClientResponse& r) {
    CAPTURE(r.raw);
    CHECK(r.status == 200);
    CHECK(!r.complete);
    CHECK(r.closed);
}

struct HealthWait {
    bool ready = false;
    int last_status = 0;
    std::string last_body;
    std::int64_t elapsed_ms = 0;
};

inline HealthWait poll_healthy(std::uint16_t port, std::chrono::duration<double> timeout = 30s) {
    const auto start = Clock::now();
    const auto deadline = start + slack(timeout);
    const auto max_read = slack(5s);
    HealthWait out;
    std::optional<TestClient> client;
    const auto closes = [](const ClientResponse& r) {
        if (r.closed || !r.complete || r.status == 0) {
            return true;
        }
        const auto conn = r.header("Connection");
        if (!conn) {
            return false;
        }
        constexpr std::string_view close_tok = "close";
        return conn->size() == close_tok.size() &&
               std::equal(conn->begin(), conn->end(), close_tok.begin(), [](char a, char b) {
                   return std::tolower(static_cast<unsigned char>(a)) == b;
               });
    };
    for (;;) {
        if (!client || !client->connected()) {
            client.emplace(port);
        }
        if (client && client->connected()) {
            if (!client->send("GET /health HTTP/1.1\r\nHost: x\r\n\r\n")) {
                client.reset();
            } else {
                const auto remaining = deadline - Clock::now();
                if (remaining <= Clock::duration::zero()) {
                    break;
                }
                const ClientResponse r =
                    client->read_response(std::chrono::duration<double>(std::min(remaining, max_read)));
                if (r.status != 0) {
                    out.last_status = r.status;
                    out.last_body = r.body;
                }
                if (r.status == 200 && r.complete) {
                    out.ready = true;
                    out.elapsed_ms =
                        std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
                    return out;
                }
                if (closes(r)) {
                    client.reset();
                }
            }
        }
        const auto now = Clock::now();
        if (now >= deadline) {
            break;
        }
        std::this_thread::sleep_for(std::min<Clock::duration>(25ms, deadline - now));
    }
    out.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    return out;
}

inline void wait_healthy(std::uint16_t port, std::chrono::duration<double> timeout = 30s) {
    const HealthWait r = poll_healthy(port, timeout);
    REQUIRE_MESSAGE(
        r.ready,
        "/health never 200 after " << r.elapsed_ms << " ms (last status=" << r.last_status << ", body=" << r.last_body
                                   << ")");
}

}  // namespace ttiom::test::server
