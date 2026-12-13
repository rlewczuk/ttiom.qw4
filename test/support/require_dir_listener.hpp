// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <doctest/doctest.h>

#include "test_paths.hpp"

namespace ttiom::test {

// Base doctest::IReporter with empty overrides so listeners only override the callbacks they need.
struct EmptyReporter : doctest::IReporter {
    explicit EmptyReporter(const doctest::ContextOptions&) {}
    void report_query(const doctest::QueryData&) override {}
    void test_run_start() override {}
    void test_run_end(const doctest::TestRunStats&) override {}
    void test_case_start(const doctest::TestCaseData&) override {}
    void test_case_reenter(const doctest::TestCaseData&) override {}
    void test_case_end(const doctest::CurrentTestCaseStats&) override {}
    void test_case_exception(const doctest::TestCaseException&) override {}
    void subcase_start(const doctest::SubcaseSignature&) override {}
    void subcase_end() override {}
    void log_assert(const doctest::AssertData&) override {}
    void log_message(const doctest::MessageData&) override {}
    void test_case_skipped(const doctest::TestCaseData&) override {}
};

// Priority-0 listener: skips at test_run_start when $TTIOM_DATA_DIR/refdata is not a directory.
struct RequireRefdata : EmptyReporter {
    using EmptyReporter::EmptyReporter;
    void test_run_start() override { (void)require_dir_or_skip("TTIOM_DATA_DIR", "refdata"); }
};

}  // namespace ttiom::test
