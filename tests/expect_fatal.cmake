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

# RUN A PROBE THAT MUST BE REFUSED, AND CHECK THAT IT WAS REFUSED *HERE*.
#
# ctest's WILL_FAIL is not enough for these:
#
#  - It does not invert a death by SIGNAL.  abort() reaches ctest as
#    "Subprocess aborted", which is a hard failure whatever WILL_FAIL says.
#    Under mpiexec the launcher converts the signal into an exit code first
#    and it happens to work, so whether the test passes depends on whether the
#    build has MPI - which is not a property of the rule being tested.
#  - It inverts ANY non-zero exit, so a probe that merely declines to run
#    (exit 77) is reported as a pass.  barrier_regression_poisoncap_overflow
#    did exactly that in every MPI-less build: 0.07s, no output, green.
#  - It says nothing about WHERE the process died.  A probe that dies for an
#    unrelated reason keeps passing - not hypothetical: the first version of
#    'redbig' aborted on over-arrival in BOTH the guarded and the unguarded
#    build, so it discriminated nothing while looking like coverage.
#
# WHY THIS KEYS ON THE PROBE'S OWN OUTPUT AND NOT ON THE FATAL MESSAGE.
#  The obvious check is to require Realm's fatal text.  It does not work:
#  whether that message reaches stdout or stderr varies with build
#  configuration (measured - in a default-flags build neither stream carries
#  it, and stderr is empty even of the signal notice).  A test keyed on it
#  therefore passes or fails for reasons unrelated to the barrier rule.
#  Instead, each probe prints a SURVIVAL MARKER after the call that was
#  supposed to be refused.  Dying means the marker never appears; being
#  wrongly accepted means it does.  That depends only on the probe's own
#  fflush'd writes.
#
# AND WHY ABSENCE IS NOT ENOUGH ON ITS OWN.  Requiring only that the survival
#  marker is missing passes anything that never got far enough to print it: a
#  typo in the mode name, a missing binary, a launcher that maps a skip to 1,
#  a crash during runtime startup.  Round 6 demonstrated all four against this
#  file.  So the probe must also print a REACHED marker before the call that
#  is supposed to be refused, and this requires it: the run has to have got to
#  the illegal call, and then not survived it.
#
#   REACHED - text that must appear (printed before the illegal call)
#   FORBID  - text that must NOT appear (the probe's survival marker)
#   CMD     - the command, as a CMake list

# TWO CALLING CONVENTIONS, ONE FILE.  main grew its own expect_fatal.cmake
#  independently (for the -ll:gpu_ids tests) taking a regex in
#  EXPECTED_OUTPUT and the command after '--'; this branch grew one taking
#  CMD/REACHED/FORBID/EXPECT.  Keeping two files with the same name and
#  different semantics is how a shared utility drifts, so this accepts both -
#  and the checks that only one of them had now apply to both.  In particular
#  the exit-77 rejection below is new for EXPECTED_OUTPUT callers: a skipped
#  probe used to satisfy "the command failed".
if(NOT DEFINED CMD AND DEFINED EXPECTED_OUTPUT)
  set(_command)
  set(_after_separator FALSE)
  math(EXPR _last "${CMAKE_ARGC} - 1")
  foreach(_i RANGE 1 ${_last})
    if(_after_separator)
      list(APPEND _command "${CMAKE_ARGV${_i}}")
    elseif("${CMAKE_ARGV${_i}}" STREQUAL "--")
      set(_after_separator TRUE)
    endif()
  endforeach()
  if(NOT _command)
    message(FATAL_ERROR "expect_fatal: no command given after --")
  endif()
  set(CMD "${_command}")
  # EXPECTED_OUTPUT is a REGEX; EXPECT is a substring.  Keep them distinct.
  set(FORBID "\x01no-such-marker\x01")
  set(REACHED "")
endif()

if(NOT DEFINED CMD)
  message(FATAL_ERROR "expect_fatal: CMD is required (or EXPECTED_OUTPUT + -- <command>)")
endif()
if(NOT DEFINED FORBID)
  message(FATAL_ERROR "expect_fatal: FORBID is required")
endif()
if(NOT DEFINED REACHED)
  message(FATAL_ERROR "expect_fatal: REACHED is required")
endif()
if(DEFINED EXPECTED_OUTPUT)
  set(_skip_reached TRUE)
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

if(_rv STREQUAL "0")
  message(FATAL_ERROR
    "expect_fatal: the probe exited cleanly, but the call it makes was "
    "required to be refused.")
endif()

# Exit 77 is the probe declining to run.  That is not a pass: it never ran, so
#  it has shown nothing.  WILL_FAIL would have called this green.
if(_rv STREQUAL "77")
  message(FATAL_ERROR
    "expect_fatal: the probe SKIPPED (exit 77) - it never ran, so it has not "
    "shown anything.  Register it where it has the ranks it needs.")
endif()

# did the run reach the call at all?
string(FIND "${_all}" "${REACHED}" _reached)
if(DEFINED _skip_reached)
  set(_reached 0) # main's convention has no REACHED marker to look for
endif()
if(_reached EQUAL -1)
  message(FATAL_ERROR
    "expect_fatal: the probe never reached the call under test (result=${_rv}).\n"
    "  expected to see: ${REACHED}\n"
    "A run that died earlier - a bad mode name, a missing binary, a failure "
    "during startup - says nothing about the rule this test names.")
endif()

# OPTIONAL: pin the fatal we expect, by its text.
#
#  Dying is not by itself evidence.  A probe can reach the illegal call, die,
#  and have died for an unrelated reason - and then the test is green while the
#  rule it names goes unenforced.  That is not hypothetical: deleting the
#  trigger-time rule-9 check left 'futzero' still aborting, with exit 134 in
#  both arms, and only the ABSENCE of the rule's own fatal line distinguished
#  the broken build from the working one.
#
#  Set EXPECT to the distinctive part of the fatal.  The probe must also be run
#  with '-logfile stderr' for Realm's logger to reach this harness: a fatal
#  goes through the logger, abort() does not flush buffered stdout, and the
#  diagnostic is otherwise lost exactly when it is needed.
if(DEFINED EXPECT)
  string(FIND "${_all}" "${EXPECT}" _expect)
  if(_expect EQUAL -1)
    message(FATAL_ERROR
      "expect_fatal: the probe died (result=${_rv}) but NOT of the fatal this "
      "test names.\n"
      "  expected to see: ${EXPECT}\n"
      "A death for another reason is not evidence that this rule is enforced - "
      "the rule may have been removed entirely and the run still died.")
  endif()
endif()

string(FIND "${_all}" "${FORBID}" _pos)
if(NOT _pos EQUAL -1)
  message(FATAL_ERROR
    "expect_fatal: the probe reported that the illegal call was ACCEPTED:\n"
    "  ${FORBID}\n"
    "The run then failed for some other reason, which is not evidence for "
    "this rule.")
endif()

message(STATUS "expect_fatal: refused as required (result=${_rv})")

# main's convention: EXPECTED_OUTPUT is a REGEX over the combined output.
if(DEFINED EXPECTED_OUTPUT)
  if(NOT _all MATCHES "${EXPECTED_OUTPUT}")
    message(FATAL_ERROR
      "expect_fatal: the command failed (${_rv}), but its output does not "
      "match '${EXPECTED_OUTPUT}'")
  endif()
endif()
