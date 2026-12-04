# Copyright 2026 Stanford University, NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# RUN A COMMAND THAT MUST DIE, AND MUST DIE FOR A STATED REASON.
#
# ctest's WILL_FAIL is not enough for these:
#
#  - It does not invert a death by SIGNAL.  abort() reaches ctest as
#    "Subprocess aborted", which is a hard failure whatever WILL_FAIL says.
#    Under mpiexec the launcher converts the signal into an exit code and it
#    happens to work, so the property passes or fails depending on whether the
#    build has MPI - which is not a property of the thing being tested.
#  - It inverts ANY non-zero exit, so a test that merely declines to run (exit
#    77) is reported as a pass.
#  - It says nothing about WHY the process died.  A probe that aborts for an
#    unrelated reason keeps passing, and that is not hypothetical: 'redbig'
#    was first written so that both the guarded and the unguarded build
#    aborted, one on the rule under test and one on over-arrival.
#
# So: run the command, require that it failed, and require that it printed the
# fatal the test is named for.
#
#   EXPECT  - text that must appear in the output
#   CMD     - the command, as a CMake list

if(NOT DEFINED CMD)
  message(FATAL_ERROR "expect_fatal: CMD is required")
endif()
if(NOT DEFINED EXPECT)
  message(FATAL_ERROR "expect_fatal: EXPECT is required")
endif()

# An empty TEST_COMMAND_PREFIX or MPIEXEC_POSTFLAGS leaves empty list items,
#  and execute_process would try to run "".
list(REMOVE_ITEM CMD "")

execute_process(
  COMMAND ${CMD}
  RESULT_VARIABLE _rv
  OUTPUT_VARIABLE _out
  ERROR_VARIABLE _err
)
set(_all "${_out}${_err}")
message(STATUS "${_all}")
message(STATUS "expect_fatal: result=${_rv}")

# A clean exit means the illegal program was accepted.
if(_rv STREQUAL "0")
  message(FATAL_ERROR
    "expect_fatal: the command SUCCEEDED, but it was required to die with:\n"
    "  ${EXPECT}")
endif()

# Exit 77 is the probe declining to run (too few ranks).  That is not a pass:
#  report it as the failure it is, rather than letting WILL_FAIL dress it up.
if(_rv STREQUAL "77")
  message(FATAL_ERROR
    "expect_fatal: the probe SKIPPED (exit 77) - it never ran, so it has not "
    "shown anything.  Register it where it has the ranks it needs.")
endif()

string(FIND "${_all}" "${EXPECT}" _pos)
if(_pos EQUAL -1)
  message(FATAL_ERROR
    "expect_fatal: the command died (result=${_rv}) but NOT for the stated "
    "reason.\n  expected: ${EXPECT}\n"
    "A death for another reason is not evidence for this rule.")
endif()

message(STATUS "expect_fatal: died as required (${_rv}): ${EXPECT}")
