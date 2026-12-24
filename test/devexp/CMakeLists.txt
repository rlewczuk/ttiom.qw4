# SPDX-License-Identifier: Apache-2.0

# DEVEXP's tests (002-ENGINE/DEVEXP): one executable, a test suite per label.
add_executable(test_devexp
        devexp_test.cpp
        devexp_test.hpp
        test_devexp_card.cpp
        test_devexp_device.cpp
        test_devexp_host.cpp
)

# The host cases of the pick tables (src/devexp/tables.hpp).
target_include_directories(test_devexp
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_devexp
    PRIVATE
        ttiom_devexp_testkit
        ttiom_dense_test_support
)

ttiom_add_test(NAME host_devexp COMMAND test_devexp --test-suite=host LABEL host)
# On Coded Form (004-IQUANTS/CODED-FFN), with the emulation's AVX-512 clone: its cases 2.9 s in all (3.8 s on the
# SSE2-only build; load 4-8, io full avg60 5.5-9.5); its longest case (decode, 0 to 6 picks) 1.6 s, the prefill chunk
# 0.65 s (1.45 s on the SSE2-only build).
ttiom_add_test(NAME devexp_device COMMAND test_devexp --test-suite=device LABEL device)
# DENSE's 2,048-row prefill chunk (Acceptance 1, prefill) on two layers of Coded Form slots: 13.9 s (load 2.8-7.7, io
# full avg60 3.5-3.7), most of it the host emulation (~860 GMAC); peak RSS 1.0 GB; writes 0.3 MB besides tt-metal's
# kernel cache and logs (a cold run: 11 MB of cache, 15 MB of kernel compile temporaries, 0.3 MB of logs):
#   scripts/device-run --device --timeout 1350 -- ctest --test-dir build -R '^devexp_long$'
ttiom_add_test(NAME devexp_long COMMAND test_devexp --test-suite=long LABEL long TIMEOUT 810 LOCKS device)
