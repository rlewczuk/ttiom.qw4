# SPDX-License-Identifier: Apache-2.0

# The engine's tests (002-ENGINE/ENGINE): one executable, one ctest entry host_engine_<part> per part's suite.
add_executable(test_engine
        test_breakdown.cpp
        test_engine_cache_commands.cpp
        test_cache_lookup.cpp
        test_codec.cpp
        test_config.cpp
        test_device_backend.cpp
        test_draft_path.cpp
        test_engine_process.cpp
        test_engine_protocol.cpp
        test_engine_grammar.cpp
        test_engine_cache_restore.cpp
        test_engine_cache_ssd.cpp
        test_engine_cache_break.cpp
        test_engine_render_check.cpp
        test_cache_dump.cpp
        test_engine_kv.cpp
        test_engine_prompt_cache.cpp
        test_engine_requests.cpp
        test_engine_score.cpp
        test_engine_sessions.cpp
        test_engine_spec.cpp
        test_memory_ledger.cpp
        test_scheduler.cpp
        test_fake_backend.cpp
        test_foreign_output.cpp
        test_watchdog.cpp
        test_engine_batch_host.cpp
        support/batch_run.hpp
        support/engine_harness.hpp
        support/forwarding.hpp
        support/poll.hpp
        support/grammar.hpp
        support/strict.hpp
        support/passage.hpp
)

# The codec tests use TOKENIZER's tiny vocabulary (test/tokenizer/tiny_gguf.hpp includes tokenizer/unicode.h);
# test_device_backend.cpp's make_backend cases use moe/adapters.hpp.
target_include_directories(test_engine
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/dense
        ${PROJECT_SOURCE_DIR}/test/grammar
)

target_link_libraries(test_engine
    PRIVATE
        ttiom_test_main
        libttiom
        ttiom_grammar
        ttiom_prompt_cache
)

# The build-info case runs git in the source tree and checks the version against the project's; the process cases
# run build/ttiom and read docs/engine.md; the timeout factor scales requests' cancel-latency bound and
# cache_commands' Scale bounds.
target_compile_definitions(test_engine
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        TTIOM_VERSION="${PROJECT_VERSION}"
        TTIOM_BIN="$<TARGET_FILE:ttiom>"
        TTIOM_TEST_TIMEOUT_FACTOR=${TTIOM_TEST_TIMEOUT_FACTOR}
        TTIOM_QWEN4_TOKENIZER_GGUF="${TTIOM_QWEN4_TOKENIZER_GGUF}"
)
add_dependencies(test_engine ttiom)

ttiom_add_test(NAME host_engine_breakdown COMMAND test_engine --test-suite=breakdown LABEL host)
ttiom_add_test(NAME host_engine_config COMMAND test_engine --test-suite=config LABEL host)
ttiom_add_test(NAME host_engine_seam COMMAND test_engine --test-suite=seam LABEL host)
ttiom_add_test(NAME host_engine_watchdog COMMAND test_engine --test-suite=watchdog LABEL host)
ttiom_add_test(NAME host_engine_requests COMMAND test_engine --test-suite=requests LABEL host)
ttiom_add_test(NAME host_engine_protocol COMMAND test_engine --test-suite=protocol LABEL host)
ttiom_add_test(NAME host_engine_grammar COMMAND test_engine --test-suite=grammar LABEL host)
ttiom_add_test(NAME host_engine_score COMMAND test_engine --test-suite=score LABEL host)
# The Backend's KV I/O seam (006-CACHE/KV-IO/KV-SEAM): sizes, KvReach, FakeBackend's KV I/O, TimedBackend.
ttiom_add_test(NAME host_engine_kv COMMAND test_engine --test-suite=kv LABEL host)
ttiom_add_test(NAME host_engine_prompt_cache COMMAND test_engine --test-suite=prompt_cache LABEL host)
# The Prompt Cache commands cache.stats, get, put and delete (006-CACHE/CACHE-COMMANDS).
ttiom_add_test(NAME host_engine_cache_commands COMMAND test_engine --test-suite=cache_commands LABEL host)
# 006-CACHE/ENGINE-RESTORE: the lookup and Session choice (pure, on a real Store), then the restore at admission on
# FakeBackend.
ttiom_add_test(NAME host_engine_cache_restore COMMAND test_engine --test-suite=cache_restore LABEL host)
# 006-CACHE/SSD-READS: the SSD Tier in the engine, FakeBackend over real files in a per-case temp dir.
ttiom_add_test(NAME host_engine_cache_ssd COMMAND test_engine --test-suite=cache_ssd LABEL host)
ttiom_add_test(NAME host_engine_cache_break COMMAND test_engine --test-suite=cache_break LABEL host)
# 006-CACHE/RENDER-CHECK/CHECK-ENGINE: cache.check_render on the Step Thread: compare, stale, point at D, dumps.
ttiom_add_test(NAME host_engine_render_check COMMAND test_engine --test-suite=render_check LABEL host)
# 006-CACHE/BREAK-LOG/BREAK-DUMPS: CacheDump's names, marked texts, files, queue and bounded diff.
ttiom_add_test(NAME host_engine_cache_dump COMMAND test_engine --test-suite=cache_dump LABEL host)
ttiom_add_test(NAME host_engine_device COMMAND test_engine --test-suite=device LABEL host)
# 014-QW4-MTP/SPEC-SAMPLING: the Verify Window's masks, penalty counts and acceptance rule (src/engine/draft_path.hpp).
ttiom_add_test(NAME host_engine_draft_path COMMAND test_engine --test-suite=draft_path LABEL host)
ttiom_add_test(NAME host_engine_process COMMAND test_engine --test-suite=process LABEL host)
# Alone under ctest -j: wall-clock bounds (exit within 2-3 s, cancel within 100-150 ms, bounded diff within 2 s).
set_tests_properties(host_engine_cache_dump host_engine_process host_engine_protocol host_engine_requests
                     PROPERTIES RUN_SERIAL TRUE)
# build/ttiom on $TTIOM_MODEL with memory.cap_mib=1024, which fails at step memory before the device (no lock, ≈ 1 s).
# A suite of its own, because host_engine_process runs without the model.
ttiom_add_test(NAME host_engine_startup COMMAND test_engine --test-suite=startup LABEL host NEEDS TTIOM_MODEL)
# The host memory ledger (docs/architecture.md § 10.8): pure, but read_memory_limits' one smoke case.
ttiom_add_test(NAME host_engine_memory COMMAND test_engine --test-suite=memory LABEL host)
ttiom_add_test(NAME host_engine_sessions COMMAND test_engine --test-suite=sessions LABEL host)
ttiom_add_test(NAME host_engine_spec COMMAND test_engine --test-suite=spec LABEL host)
# The batch_* model entries' default check (BATCH/TESTS): their four bodies on --fake-backend at sessions=8.
ttiom_add_test(NAME host_engine_batch COMMAND test_engine --test-suite=batch LABEL host)
# The engine reads only its own model (ENGINE plan decision 4).
ttiom_add_test(NAME host_engine_grep COMMAND sh -c "! grep -rE 'TTIOM_(CHECKPOINT|ISTA)_DIR' app src include"
               WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} LABEL host)

# End-to-end device test of the GgufSet engine pipeline (MXFP4 bfp4_b + mixed Q8_0/BF16 bfp8_b; < 1 MiB written).
add_executable(test_device_gguf test_device_gguf.cpp)
target_include_directories(test_device_gguf PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_device_gguf PRIVATE ttiom_test_main ttiom_dense_test_support libttiom)
ttiom_add_test(NAME device_engine_gguf COMMAND test_device_gguf --test-suite=device_gguf LABEL device)

# 015-QW4-PERF/LONG-GATE/PROBE: model-level Exactness and QSA top-512 self-consistency (~68 MiB written to TempDir).
# Run: scripts/device-run --device --ram --timeout 600 -- build/test/engine/test_engine_probe_model
add_executable(test_engine_probe_model test_engine_probe_model.cpp)
target_link_libraries(test_engine_probe_model PRIVATE ttiom_test_main nlohmann_json::nlohmann_json)
target_compile_definitions(test_engine_probe_model PRIVATE TTIOM_BIN="$<TARGET_FILE:ttiom>")
add_dependencies(test_engine_probe_model ttiom)
ttiom_add_test(NAME model_engine_probe COMMAND test_engine_probe_model --test-suite=model_probe
               LABEL model TIMEOUT 600 LOCKS device ram NEEDS TTIOM_MODEL)

# 014-QW4-MTP/SPEC-SAMPLING on Qwen4's Vocabulary (qwen4_tokenizer_fixture's GGUF): the draft path's masks against a
# serial row_mask, and their cost on the pool. Alone under ctest -j: a wall-clock bound.
if(UV_EXECUTABLE)
  ttiom_add_test(NAME host_engine_draft_path_tokenizer COMMAND test_engine --test-suite=draft_path_tokenizer
                 LABEL host NEEDS TTIOM_QWEN4_CHECKPOINT_DIR)
  set_tests_properties(host_engine_draft_path_tokenizer PROPERTIES
                       FIXTURES_REQUIRED qwen4_tokenizer_fixture RUN_SERIAL TRUE)
endif()

# BATCH/TESTS' reports (ttiom-eval batch-speed and batch-quality, python/src/ttiom/eval/batch.py; default check
# python/tests/eval/test_batch.py): each engine a nested scripts/device-run job, which inherits TTIOM_LOCKS_HELD.
# Exit 0 means the report was written under $TTIOM_DATA_DIR/eval; there is no threshold.
if(UV_EXECUTABLE)
  # Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
  #   scripts/device-run --device --ram -- ctest --preset model -R '^batch_bench$'
  ttiom_add_test(NAME batch_bench
                 COMMAND ${UV_EXECUTABLE} run --project python --frozen ttiom-eval batch-speed
                         --engine $<TARGET_FILE:ttiom> --timeout 3600
                 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                 LABEL model TIMEOUT 3600 LOCKS device ram NEEDS TTIOM_MODEL TTIOM_DATA_DIR)
  # Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
  #   scripts/device-run --device --ram -- ctest --preset model -R '^batch_quality$'
  ttiom_add_test(NAME batch_quality
                 COMMAND ${UV_EXECUTABLE} run --project python --frozen ttiom-eval batch-quality
                         --engine $<TARGET_FILE:ttiom> --timeout 3600
                 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                 LABEL model TIMEOUT 3600 LOCKS device ram NEEDS TTIOM_MODEL TTIOM_DATA_DIR)
endif()
