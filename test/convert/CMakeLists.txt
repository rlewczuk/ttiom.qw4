# SPDX-License-Identifier: Apache-2.0

# The BFP8_b fixtures of python/tests/convert/test_rtn.py (run lines in rtn_fixtures.cpp); built only on request.
add_executable(rtn_fixtures EXCLUDE_FROM_ALL rtn_fixtures.cpp)
target_link_libraries(rtn_fixtures PRIVATE libttiom)
