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

#region Global Test Properties
set(TEST_RESOURCE_LOCK)
set(TEST_DEFAULT_ARGS)
set(TEST_ARGS
    ""
    CACHE STRING "Default arguments for tests"
)

if(NOT TEST_PROCESSORS)
  if(MPIEXEC_EXECUTABLE)
    set(TEST_PROCESSORS 2)
  else()
    set(TEST_PROCESSORS 1)
  endif()
endif()

# The MPI launcher goes in front of the integration tests' commands rather than into
#  the TEST_LAUNCHER test property: that property only exists from CMake 3.29, and even
#  there it is only applied when the command names an executable target - the
#  integration tests use $<TARGET_FILE:...>, so with the property every one of them ran
#  on a single rank.
set(TEST_COMMAND_PREFIX ${CMAKE_TEST_LAUNCHER})
if(MPIEXEC_EXECUTABLE)
  list(APPEND TEST_COMMAND_PREFIX "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG}
       ${TEST_PROCESSORS} ${MPIEXEC_PREFLAGS}
  )
  list(APPEND TEST_RESOURCE_LOCK network)
endif()

if(REALM_USE_CUDA OR REALM_USE_HIP)
  list(APPEND TEST_RESOURCE_LOCK gpu)
  list(APPEND TEST_DEFAULT_ARGS -ll:gpu 1)
  set(TEST_USE_GPU TRUE)
  set(TEST_GPU_LIBS $<TARGET_NAME_IF_EXISTS:CUDA::cudart> $<TARGET_NAME_IF_EXISTS:hip::host>)
endif()

if(REALM_USE_KOKKOS AND REALM_USE_OPENMP)
  list(APPEND TEST_DEFAULT_ARGS -ll:ocpu 1 -ll:onuma 0)
endif()

if(NOT TEST_ARGS)
  set(TEST_ARGS ${TEST_DEFAULT_ARGS})
endif()

if(REALM_USE_PYTHON)
  list(APPEND TEST_ENV "REALM_PYTHON_LIB=$<TARGET_FILE:Python3::Python>")
endif()

if(REALM_USE_UCX)
  list(APPEND TEST_LIB_PATH "$<TARGET_FILE_DIR:realm_ucp_bootstrap_mpi>")
endif()
cmake_path(CONVERT "${TEST_LIB_PATH}" TO_NATIVE_PATH_LIST TEST_LIB_PATH NORMALIZE)

# tells rank_count_check how many ranks the launcher below is supposed to start, so
#  that a launcher that silently stops applying fails the suite instead of turning
#  every multi-rank test into a single-rank one
list(APPEND TEST_ENV "REALM_TEST_EXPECTED_RANKS=${TEST_PROCESSORS}")

#endregion

# TODO(cperry): Move these tests to this directory
set(REALM_TEST_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
cmake_path(ABSOLUTE_PATH REALM_TEST_DIR BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)

#region Unit Tests

cpmfindpackage(
  NAME
  googletest
  GIT_REPOSITORY
  https://github.com/google/googletest.git
  GIT_TAG
  v1.15.2
  EXCLUDE_FROM_ALL
  YES
  SYSTEM
  YES
  OPTIONS
  "INSTALL_GTEST OFF"
  "BUILD_SHARED_LIBS OFF"
)
if(googletest_ADDED)
  set_property(GLOBAL APPEND PROPERTY PACKAGES_FOUND googletest)
  get_property(_NOT_FOUND GLOBAL PROPERTY PACKAGES_NOT_FOUND)
  list(REMOVE_ITEM _NOT_FOUND googletest)
  set_property(GLOBAL PROPERTY PACKAGES_NOT_FOUND "${_NOT_FOUND}")
endif()

list(
  APPEND
  REALM_UNIT_TESTS
  # NOTE: tests/unit_tests/barrier_test.cc is deliberately NOT here, and never
  #  has been - `git log -S"barrier_test.cc" -- tests/CMakeLists.txt` is empty.
  #  798 lines and ~30 BarrierImpl tests that have never been compiled.  It no
  #  longer builds: it is written against a BarrierCommunicator indirection
  #  that decision Q8 deliberately removed, and against an older TimeLimit
  #  signature (74 errors).  Reviving it is a real piece of work and does not
  #  belong to this change; it is reported rather than silently enabled.
  barrier_plan_test.cc
  striped_rwlock_test.cc
  actmsg_fragmentation_test.cc
  actmsg_chunked_send_test.cc
  bgwork_test.cc
  fragmented_message_test.cc
  incoming_message_manager_test.cc
  memcpy_channel_test.cc
  comp_queue_test.cc
  event_test.cc
  multicast_test.cc
  path_cache_test.cc
  transfer_utils_test.cc
  ib_redistribute_test.cc
  address_list_test.cc
  cmdline_parser_test.cc
  sequence_assembler_test.cc
  dynamic_table_test.cc
  range_allocator_test.cc
  pri_queue_test.cc
  intrusive_list_test.cc
  repl_heap_test.cc
  nodeset_test.cc
  transfer_iterator_test.cc
  idindexed_fields_iterator_test.cc
  lowlevel_dma_test.cc
  circ_queue_test.cc
  gather_scatter_test.cc
  sparsity_map_test.cc
  addrsplit_channel_test.cc
  topology_test.cc
  hash.cc
  hpp_span_test.cc
  hpp_runtime_test.cc
  hpp_event_test.cc
  key_value_store_test.cc
  deferred_alloc_test.cc
  logging_test.cc
  timers_test.cc
)
if(REALM_USE_OPENMP AND NOT REALM_OPENMP_SYSTEM_RUNTIME)
  list(APPEND REALM_UNIT_TESTS openmp_threadpool_test.cc)
endif()
list(TRANSFORM REALM_UNIT_TESTS PREPEND "${REALM_TEST_DIR}/unit_tests/")
add_executable(realm_unit_tests ${REALM_UNIT_TESTS})
# Needed for designated initializers
# TODO(apriakhin): to be removed
target_compile_features(realm_unit_tests PUBLIC cxx_std_20)
target_link_libraries(
  realm_unit_tests PRIVATE realm_obj GTest::gmock_main ${REALM_LIBRARIES} ${REALM_EXTRA_OBJS}
)

# TODO(wei): To be merged into realm_unit_tests once runtime singleton is
# removed from all unit tests
list(
  APPEND
  REALM_C_UNIT_TESTS
  c_processor_query.cc
  c_memory_query.cc
  c_processor_attr.cc
  c_memory_attr.cc
  c_processor_task.cc
  c_event.cc
  c_barrier.cc
  c_inst.cc
  c_external_inst.cc
  c_inst_copy.cc
  c_runtime_version.cc
  c_runtime_attr.cc
  c_affinity.cc
  best_affinity_test.cc
  machine_query_cache_test.cc
)
list(TRANSFORM REALM_C_UNIT_TESTS PREPEND "${REALM_TEST_DIR}/unit_tests/")
add_executable(realm_c_unit_tests ${REALM_C_UNIT_TESTS})
# Needed for designated initializers
# TODO(apriakhin): to be removed
target_compile_features(realm_c_unit_tests PUBLIC cxx_std_20)
target_link_libraries(
  realm_c_unit_tests PRIVATE realm_obj GTest::gmock_main ${REALM_LIBRARIES} ${REALM_EXTRA_OBJS}
)

# Verifies that constructing a GenEventImpl performs no heap allocations.  It replaces
# the global operator new/delete to count allocations, so it lives in its own
# executable and is skipped under sanitizers (which install their own allocator hooks).
if(NOT REALM_SANITIZER OR REALM_SANITIZER STREQUAL "NONE")
  add_executable(realm_event_alloc_test "${REALM_TEST_DIR}/unit_tests/event_alloc_test.cc")
  target_link_libraries(
    realm_event_alloc_test PRIVATE realm_obj GTest::gmock_main ${REALM_LIBRARIES}
                                   ${REALM_EXTRA_OBJS}
  )
endif()

include(GoogleTest)
if(REALM_USE_PYTHON)
  add_executable(realm_python_interpreter_test unit_tests/python_interpreter_test.cc)
  target_link_libraries(
    realm_python_interpreter_test PRIVATE realm_obj GTest::gmock_main ${REALM_LIBRARIES}
                                          ${REALM_EXTRA_OBJS}
  )
  add_test(NAME python_interpreter_shutdown COMMAND realm_python_interpreter_test)
  set_tests_properties(
    python_interpreter_shutdown PROPERTIES LABELS "unit" ENVIRONMENT
                                           "REALM_PYTHON_LIB=$<TARGET_FILE:Python3::Python>"
  )
endif()

if((NOT REALM_SANITIZER OR REALM_SANITIZER STREQUAL "NONE")
   AND NOT WIN32
   AND NOT CMAKE_CROSSCOMPILING
)
  gtest_discover_tests(realm_unit_tests NO_PRETTY_TYPES NO_PRETTY_VALUES PROPERTIES LABELS "unit")
  gtest_discover_tests(
    realm_event_alloc_test NO_PRETTY_TYPES NO_PRETTY_VALUES PROPERTIES LABELS "unit"
  )
  # Discover c_unit_tests but exclude BestAffinityTest (runtime init not safe for per-test isolation)
  gtest_discover_tests(
    realm_c_unit_tests NO_PRETTY_TYPES NO_PRETTY_VALUES TEST_FILTER "-BestAffinityTest.*"
    PROPERTIES LABELS "unit"
  )
  # Add BestAffinityTest as a single batch test
  add_test(NAME BestAffinityTest COMMAND $<TARGET_FILE:realm_c_unit_tests>
                                         "--gtest_filter=BestAffinityTest.*"
  )
  set_tests_properties(BestAffinityTest PROPERTIES LABELS "unit")
else()
  add_test(NAME realm_unit_tests COMMAND $<TARGET_FILE:realm_unit_tests>)
  add_test(NAME realm_c_unit_tests COMMAND $<TARGET_FILE:realm_c_unit_tests>)
  set_tests_properties(realm_unit_tests realm_c_unit_tests PROPERTIES LABELS "unit")
  if(TARGET realm_event_alloc_test)
    add_test(NAME realm_event_alloc_test COMMAND $<TARGET_FILE:realm_event_alloc_test>)
    set_tests_properties(realm_event_alloc_test PROPERTIES LABELS "unit")
  endif()
endif()

if(REALM_SANITIZER STREQUAL "ASAN")
  # Disable leak checking on realm_unit_tests
  # TODO(apriakhin): fix this
  set_tests_properties(realm_unit_tests PROPERTIES ENVIRONMENT "ASAN_OPTIONS=detect_leaks=0")
endif()

if(REALM_ENABLE_COVERAGE)
  if(OPENCPPCOV_PATH)
    cmake_path(CONVERT ${PROJECT_SOURCE_DIR} TO_NATIVE_PATH_LIST NATIVE_SRC_DIR)
    cmake_path(CONVERT ${PROJECT_BINARY_DIR} TO_NATIVE_PATH_LIST NATIVE_BIN_DIR)
    add_custom_target(
      coverage
      COMMAND
        "${OPENCPPCOV_PATH}" "--export_type=cobertura:${NATIVE_BIN_DIR}\\coverage.xml"
        --cover_children --sources "${NATIVE_SRC_DIR}" --modules "${NATIVE_BIN_DIR}"
        --excluded_sources "${NATIVE_BIN_DIR}\\_deps" -- "${CMAKE_CTEST_COMMAND}" -T Test -T
        Coverage -L unit
      BYPRODUCTS coverage.xml
      WORKING_DIRECTORY ${PROJECT_BINARY_DIR}
      DEPENDS realm_unit_tests realm_c_unit_tests VERBATIUM
      COMMENT "Running opencppcoverage to produce Cobertura coverage report"
    )
    # Show info where to find the report
    add_custom_command(
      TARGET coverage
      POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E echo
              "Cobertura coverage report saved in ${PROJECT_BINARY_DIR}/coverage.xml"
    )
  else()
    set(CODE_COVERAGE_VERBOSE TRUE)
    set(GCOVR_ADDITIONAL_ARGS "-j")
    append_coverage_compiler_flags_to_target(realm_unit_tests)
    append_coverage_compiler_flags_to_target(realm_c_unit_tests)
    # TODO(cperry): fix base directory when sources are moved over
    setup_target_for_coverage_gcovr_xml(
      NAME
      coverage
      EXECUTABLE
      "${CMAKE_CTEST_COMMAND}"
      -T
      Test
      -T
      Coverage
      -L
      unit
      DEPENDENCIES
      realm_unit_tests
      realm_c_unit_tests
      BASE_DIRECTORY
      "${REALM_TEST_DIR}/../.."
      EXCLUDE
      "${PROJECT_BINARY_DIR}/*"
      "${REALM_TEST_DIR}/*"
    )
  endif()
endif()

#endregion

#region Integration Tests
set(_integ_list)
# Tests whose NAME is not also a target: extra registrations on a binary that
#  is built elsewhere.  They belong here and not in _integ_list, because the
#  'check' target DEPENDS on _integ_list and would look for a target or file
#  of that name.  (main calls these "tests that reuse an integration test
#  executable with different arguments", which is the same set.)
set(_integ_extra_tests)

# Given target and list of sources, compiles the executable and adds it as a test, with the default benchmark arguments
# TODO(cperry): make a cmake script that will allow to override test arguments at runtime
macro(add_integration_test target)
  add_executable(${target} ${ARGN})
  if(REALM_USE_HIP)
    set(SRC_LIST ${ARGN})
    list(FILTER SRC_LIST INCLUDE REGEX "\.cu")
    list(TRANSFORM SRC_LIST REPLACE ".*:(.*\.cu)>" "\\1")
    set_source_files_properties(${SRC_LIST} PROPERTIES LANGUAGE HIP)
  endif()
  target_link_libraries(${target} Realm::Realm)
  add_test(NAME ${target} COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:${target}>
                                  ${MPIEXEC_POSTFLAGS} ${${target}_ARGS}
  )
  set_property(
    TEST ${target} PROPERTY RESOURCE_LOCK $<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}
                            ${${target}_RESOURCE_LOCK}>
  )
  if(REALM_USE_UCX)
    add_dependencies(${target} realm_ucp_bootstrap_mpi)
  endif()
  list(APPEND _integ_list ${target})
endmacro()

add_integration_test(version_check "${REALM_TEST_DIR}/version_check.cc")
add_integration_test(rank_count_check "${REALM_TEST_DIR}/rank_count_check.cc")
# startup with an MPI whose barrier can return before its last message is delivered
if(CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND REALM_USE_SHM
   AND REALM_USE_MPI
   AND MPIEXEC_EXECUTABLE
   AND TEST_PROCESSORS GREATER 1
)
  set(mpi_startup_progress_ARGS -ll:networks mpi)
  add_integration_test(mpi_startup_progress "${REALM_TEST_DIR}/mpi_startup_progress.cc")
  target_link_libraries(mpi_startup_progress MPI::MPI_CXX)
  # Make the MPI wrappers visible when Realm is linked as a shared library.
  set_target_properties(mpi_startup_progress PROPERTIES ENABLE_EXPORTS TRUE)
  add_test(NAME mpi_startup_asymmetric_csize
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:mpi_startup_progress> ${MPIEXEC_POSTFLAGS}
                   ${mpi_startup_progress_ARGS} -test:asymmetric-csize
  )
  set_tests_properties(
    mpi_startup_progress mpi_startup_asymmetric_csize PROPERTIES RESOURCE_LOCK
                                                                 "${TEST_RESOURCE_LOCK}" TIMEOUT 60
  )
  list(APPEND _integ_extra_tests mpi_startup_asymmetric_csize)
endif()
if(REALM_USE_CUDA AND TEST_PROCESSORS GREATER 1)
  add_integration_test(cuda_ipc_startup "${REALM_TEST_DIR}/gpu_ipc_startup.cc")
  add_test(NAME cuda_ipc_startup_gpu_on_peer
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:cuda_ipc_startup> ${MPIEXEC_POSTFLAGS}
                   -test:gpu-rank 1
  )
  add_test(NAME cuda_ipc_startup_ipc_disabled
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:cuda_ipc_startup> ${MPIEXEC_POSTFLAGS}
                   -test:gpu-rank -1 -test:ipc-disabled-rank 1
  )
  set_tests_properties(
    cuda_ipc_startup cuda_ipc_startup_gpu_on_peer cuda_ipc_startup_ipc_disabled
    PROPERTIES RESOURCE_LOCK "${TEST_RESOURCE_LOCK}" TIMEOUT 60
  )
  list(APPEND _integ_extra_tests cuda_ipc_startup_gpu_on_peer cuda_ipc_startup_ipc_disabled)
endif()
if(REALM_USE_HIP
   AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND TEST_PROCESSORS GREATER 1
)
  set(hip_ipc_startup_ARGS -test:backend hip)
  add_integration_test(hip_ipc_startup "${REALM_TEST_DIR}/gpu_ipc_startup.cc")
  add_test(NAME hip_ipc_startup_gpu_on_peer
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:hip_ipc_startup> ${MPIEXEC_POSTFLAGS}
                   ${hip_ipc_startup_ARGS} -test:gpu-rank 1
  )
  add_test(NAME hip_ipc_shutdown
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:hip_ipc_startup> ${MPIEXEC_POSTFLAGS}
                   ${hip_ipc_startup_ARGS} -test:gpu-rank -1 -test:ipc-disabled-rank 1
  )
  set_tests_properties(
    hip_ipc_startup hip_ipc_startup_gpu_on_peer hip_ipc_shutdown
    PROPERTIES RESOURCE_LOCK "${TEST_RESOURCE_LOCK}" TIMEOUT 60
  )
  list(APPEND _integ_extra_tests hip_ipc_startup_gpu_on_peer hip_ipc_shutdown)
endif()
add_integration_test(serializing "${REALM_TEST_DIR}/serializing.cc")
set(ctxswitch_ARGS -ll:io 1 -t 30 -i 10000)
add_integration_test(ctxswitch "${REALM_TEST_DIR}/ctxswitch.cc")
add_integration_test(barrier_reduce "${REALM_TEST_DIR}/barrier_reduce.cc")
# barrier_arrivals.cc existed but was never registered, so it was neither built nor run.
add_integration_test(barrier_arrivals "${REALM_TEST_DIR}/barrier_arrivals.cc")
# the deviation driver (tla/SCALE_TEST_PLAN.md) - forces the protocol cases the
#  other barrier tests never reach, and destroys its barriers so counters dump
add_integration_test(barrier_scale_test "${REALM_TEST_DIR}/barrier_scale_test.cc")

# The barrier regression corpus: one mode per bug found in review, kept in-tree so
#  a fix cannot be silently undone by a later round.  Uses the internals
#  (barrier_impl.h) like actmsg_chunking, so it links realm_obj rather than the
#  public Realm::Realm.  Modes needing more ranks than the job has exit 77 (SKIP).
add_executable(barrier_regression_test "${REALM_TEST_DIR}/barrier_regression_test.cc")
target_link_libraries(
  barrier_regression_test PRIVATE realm_obj ${REALM_LIBRARIES} ${REALM_EXTRA_OBJS}
)
set_target_properties(barrier_regression_test PROPERTIES ENABLE_EXPORTS TRUE)

# Modes that reach what they probe at the rank count ctest runs locally.
# crossgen guards the rule-9 change: it needs one rank, so CI runs it too
# 'zeroval' is here for the same reason as 'advpast': one rank, no traffic, and
#  it pins a contract rule that a change to the arrival path broke once already
#  this round (RULINGS.md Z1 - a zero count does nothing, WHATEVER else the call
#  carries, and the C and C++ bindings must agree about that).
set(_barrier_regression_local bigcount poisoncap reclaimlead selfchain deferalter
                              advpast crossgen zeroval)
foreach(_m IN LISTS _barrier_regression_local)
  add_test(
    NAME barrier_regression_${_m}
    COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:barrier_regression_test>
            ${MPIEXEC_POSTFLAGS} -mode ${_m} -ll:cpu 2
  )
  set_tests_properties(
    barrier_regression_${_m} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300
                                        RESOURCE_LOCK "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>"
  )
  list(APPEND _integ_extra_tests barrier_regression_${_m})
endforeach()

# ---- THE MULTI-RANK BARRIER PROBES -----------------------------------------
#
# Everything that guards the scalable arrival protocol is about what one
#  PROCESS can see of another's arrivals: a relay going silent, a plan that
#  cannot describe the traffic, a watermark only the owner knows.  None of it
#  is reachable with one rank and extra cpu threads, so until now none of it ran
#  in CI at all - and a probe that skips is not coverage ("SKIPPED is not
#  evidence of anything").
#
# These run on their OWN rank count rather than TEST_PROCESSORS, deliberately:
#  raising that would move every integration test in the suite to 4 ranks, and
#  the only thing being asked for here is more ranks for these ten.
#
# MEASURED BEFORE BEING REGISTERED, in the shape a CI runner actually has - N
#  processes sharing N cores, one Realm cpu thread each, rather than the
#  node-per-rank shape a cluster gives.  All ten pass at 4, 6 and 8 ranks, and
#  each takes about five seconds including MPI startup.  That matters because
#  every one of these fails by HANGING, which is exactly what an oversubscribed
#  runner makes a healthy run look like.
#
# RADIX 2 IS NOT OPTIONAL.  Several of these check a report RATE, and
#  require_radix() exits 4 - a failure, not a skip - at any other radix, because
#  at the default radix of 8 an 8-rank tree is owner-to-all and a healthy run
#  gives the rate those oracles treat as a collapsed tree.
set(BARRIER_MULTIRANK_RANKS
    4
    CACHE STRING "Ranks for the multi-rank barrier probes (>= 4; 6 and 8 also pass)"
)
set(_barrier_regression_multirank
    pwait arronly allalter farfut recovery relocall planreturn pullstag cycleN
    relocswitch stepreact a7chain arrdepart netzero installslack taketurns
    stranded
)
# ... AND THE VARIANTS, which are separate PROBES and not separate settings of
#  one.  'farfut -variant 1' and 'stepreact -variant 1' build a COALESCING
#  drain - several generations completed in one critical section - and variant 0
#  of each cannot reach that path at all.  Registering only variant 0 left the
#  coalescing half of M-30 and the whole of G11-01's prune-side arm untested in
#  CI, which is how both were found by a reviewer rather than by this suite.
#  Each entry is 'name|mode|extra args', separated with '|' and NOT with ';':
#  a ';' inside an entry makes the entry itself two list elements, which is how
#  the first version of this registered a test called
#  'barrier_regression_mr_1' twice and failed configure outright.
#
#  'stepreact -variant 1' is DELIBERATELY NOT HERE.  It reports INCOMPLETE
#  (exit 7, which is not a skip code) on a correct build, because the case it
#  aims at appears to be unreachable while a plan is live: the reserved arrival
#  an alteration obliges is BYPASSED, so at the generation the alteration names
#  'ts_acc + subtree_quota' exceeds expected() by exactly one and R3-07's slack
#  valve flushes that generation - which then yields evidence of its own, ABOVE
#  the step, and the drain prefers the highest generation that yields anything.
#  Measured on both arms at 4 and at 8 ranks: stale_discarded = 0 identically,
#  which is the signature of a probe that does not reach its branch rather than
#  of a fix that does not work.  The probe is kept and run on the cluster
#  because the argument above is an argument, not a proof; registering it here
#  would put a red test in CI to record an open question.
set(_barrier_regression_multirank_variants
    "farfut_coalesce|farfut|-variant 1" "farfut_early|farfut|-variant 2"
    "a7chain_overcancel|a7chain|-variant 1"
    "taketurns_alter|taketurns|-variant 1"
    "netzero_periodic|netzero|-variant 1"
    "planreturn_short|planreturn|-variant 2")
#  AND THE ONES THAT NEED MORE RANKS THAN CI's DEFAULT.  'valveleaf -variant 1'
#  is the ONLY test of the slack valve's receipt half and it needs a leaf under
#  a relay, which at radix 2 is six ranks - eight to have one spare.  Registered
#  conditionally rather than left out, so a site that raises
#  BARRIER_MULTIRANK_RANKS gets the coverage without editing this file.
if(BARRIER_MULTIRANK_RANKS GREATER_EQUAL 8)
  list(APPEND _barrier_regression_multirank_variants
       "valveleaf_receipt|valveleaf|-variant 1"
  )
endif()
# A LAUNCHER IS NOT A NETWORK (round 11, G11-04).  'mpiexec' being on PATH says
#  only that four PROCESSES can be started; without a network module compiled in,
#  Realm gives each of them its own single-rank runtime, num_ranks() is 1 in all
#  four, and every probe here exits 77.  SKIP_RETURN_CODE turns that into a tidy
#  "Skipped" - a test that could never run, in a build that could never run it,
#  reported as if it had been considered.  The neighbouring poisoncap_overflow
#  has no such escape: expect_fatal.cmake refuses to score a skip, so on a
#  build with mpiexec and no network it goes RED for a reason that has nothing
#  to do with the barrier.  Both are gated on a network module from here on.
set(_realm_have_network FALSE)
if(REALM_USE_GASNETEX OR REALM_USE_MPI OR REALM_USE_UCX)
  set(_realm_have_network TRUE)
endif()
if(MPIEXEC_EXECUTABLE AND _realm_have_network AND (BARRIER_MULTIRANK_RANKS GREATER_EQUAL 4))
  # OVERSUBSCRIPTION, PORTABLY.  A runner may offer fewer slots than this asks
  #  for, and Open MPI REFUSES to start more ranks than it sees slots for.  The
  #  command-line flag for allowing it is not portable - '--oversubscribe' is
  #  Open MPI 4, PRRTE (Open MPI 5) wants '--map-by :OVERSUBSCRIBE', and either
  #  is an error on MPICH - so the first attempt at this passed
  #  '--oversubscribe' after sniffing the launcher's version string, and CI
  #  still failed with 'prte-rmaps-base:alloc-error' on four configurations.
  #
  #  The MCA environment variables cover both generations and are ignored by a
  #  launcher that does not know them, so there is no version to detect.
  set(_barrier_mr_env
      OMPI_MCA_rmaps_base_oversubscribe=1
      PRTE_MCA_rmaps_base_oversubscribe=1
      PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
  )
  # ... AND THEN ASK, rather than assume.  A capability check at configure time
  #  is the difference between "these probes did not run here" and a red CI on
  #  a machine that was never going to be able to run them.  It launches the
  #  requested ranks on a trivial program with exactly the environment the tests
  #  will use.
  #  EXACTLY the command shape add_test() uses below, down to
  #  ${CMAKE_TEST_LAUNCHER} in front and ${MPIEXEC_POSTFLAGS} behind the
  #  program (round 11, G11-04).  A probe that omits either answers a different
  #  question from the one the tests ask: on a cross-compiled or containerised
  #  build the launcher prefix is what makes the program runnable at all, and
  #  MPIEXEC_POSTFLAGS is where a site puts the flags its mpiexec requires.  A
  #  probe that passes where the tests fail is worse than no probe.
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E env ${_barrier_mr_env} ${CMAKE_TEST_LAUNCHER}
            "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG}
            ${BARRIER_MULTIRANK_RANKS} ${MPIEXEC_PREFLAGS} ${CMAKE_COMMAND} -E true
            ${MPIEXEC_POSTFLAGS}
    RESULT_VARIABLE _barrier_mr_launch_rc
    OUTPUT_VARIABLE _barrier_mr_launch_out
    ERROR_VARIABLE _barrier_mr_launch_out
    TIMEOUT 120
  )
  if(NOT _barrier_mr_launch_rc EQUAL 0)
    # SAID OUT LOUD.  A silently unregistered probe is the same failure as a
    #  skipped one reported as a pass, and this branch has been bitten by that.
    message(
      STATUS
        "Realm: NOT registering the multi-rank barrier probes - ${MPIEXEC_EXECUTABLE} "
        "could not launch ${BARRIER_MULTIRANK_RANKS} ranks (exit ${_barrier_mr_launch_rc}). "
        "Everything guarding the scalable arrival protocol needs ranks, so this build "
        "does not test it. Lower BARRIER_MULTIRANK_RANKS below 4 only if you accept that."
    )
  else()
    foreach(_m IN LISTS _barrier_regression_multirank)
      add_test(
        NAME barrier_regression_mr_${_m}
        COMMAND
          ${CMAKE_COMMAND} -E env ${_barrier_mr_env} ${CMAKE_TEST_LAUNCHER}
          "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} ${BARRIER_MULTIRANK_RANKS}
          ${MPIEXEC_PREFLAGS} $<TARGET_FILE:barrier_regression_test> ${MPIEXEC_POSTFLAGS}
          -mode ${_m} -ll:cpu 1 -ll:barrier_plan_radix 2
      )
      set_tests_properties(
        barrier_regression_mr_${_m}
        PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 RESOURCE_LOCK
                   "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>"
      )
      list(APPEND _integ_extra_tests barrier_regression_mr_${_m})
      list(APPEND _barrier_mr_tests barrier_regression_mr_${_m})
    endforeach()
    foreach(_v IN LISTS _barrier_regression_multirank_variants)
      string(REPLACE "|" ";" _vparts "${_v}")
      list(GET _vparts 0 _vname)
      list(GET _vparts 1 _vmode)
      list(GET _vparts 2 _vargs_str)
      separate_arguments(_vargs UNIX_COMMAND "${_vargs_str}")
      add_test(
        NAME barrier_regression_mr_${_vname}
        COMMAND
          ${CMAKE_COMMAND} -E env ${_barrier_mr_env} ${CMAKE_TEST_LAUNCHER}
          "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} ${BARRIER_MULTIRANK_RANKS}
          ${MPIEXEC_PREFLAGS} $<TARGET_FILE:barrier_regression_test> ${MPIEXEC_POSTFLAGS}
          -mode ${_vmode} ${_vargs} -ll:cpu 1 -ll:barrier_plan_radix 2
      )
      set_tests_properties(
        barrier_regression_mr_${_vname}
        PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 RESOURCE_LOCK
                   "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>"
      )
      list(APPEND _integ_extra_tests barrier_regression_mr_${_vname})
      list(APPEND _barrier_mr_tests barrier_regression_mr_${_vname})
    endforeach()
  endif()
endif()

# The poison cap's overflow side: exceeding REALM_BARRIER_POISON_LIMIT is a
#  deliberate abort, so the test passes only when the run FAILS.
# '-gens 0' asks the probe for LIMIT+1 generations, so neither this
#  registration nor the probe hardcodes the cap - it is a build-time setting
#  (-DREALM_BARRIER_POISON_LIMIT) and '-gens 17' was only right for the default
#  build.  At a smaller cap the run aborted for an unrelated reason; at a
#  larger one it never reached the limit at all.
#
# expect_fatal.cmake rather than WILL_FAIL, for the reason recorded above it:
#  WILL_FAIL does not invert a signal death, and it scores an exit-77 SKIP as a
#  pass.  EXPECT pins the poison fatal so a death for any other reason fails.
# REGISTERED ONLY WHERE IT CAN RUN.  poisoncap needs >= 2 ranks, so without a
#  launcher this probe exits 77 and has shown nothing.  It used to carry
#  SKIP_RETURN_CODE 77 and report a tidy "Skipped" - a test that cannot
#  execute, in a build that cannot run it, indistinguishable from a pass in
#  the summary line.  expect_fatal refuses to score a skip, which is how that
#  came to light; not registering it at all is the honest answer, because then
#  nothing claims to have been checked.
if(MPIEXEC_EXECUTABLE AND _realm_have_network)
  add_test(
    NAME barrier_regression_poisoncap_overflow
    COMMAND ${CMAKE_COMMAND}
            "-DREACHED=poisoncap"
            "-DFORBID=poisoncap: FAIL"
            "-DEXPECT=barrier poisoned more than"
            "-DCMD=${TEST_COMMAND_PREFIX};$<TARGET_FILE:barrier_regression_test>;${MPIEXEC_POSTFLAGS};-mode;poisoncap;-gens;0;-ll:cpu;2;-logfile;stderr"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_fatal.cmake
  )
  set_tests_properties(
    barrier_regression_poisoncap_overflow
    PROPERTIES TIMEOUT 300 RESOURCE_LOCK
               "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>"
  )
  list(APPEND _integ_extra_tests barrier_regression_poisoncap_overflow)
endif()

# R8-06: rule 9 on a future generation NOBODY EVER TOUCHES.  It needs one rank
#  and is registered unconditionally, and EXPECT pins the message rather than
#  the death - the defect it guards was SILENCE, so a probe that passed on any
#  abort would not tell a diagnostic from a crash.
add_test(
  NAME barrier_regression_zerohang
  COMMAND ${CMAKE_COMMAND}
          "-DREACHED=zerohang: generation 2 issued"
          "-DFORBID=zerohang: FAIL"
          "-DEXPECT=barrier arrival count driven to zero or below"
          "-DCMD=${TEST_COMMAND_PREFIX};$<TARGET_FILE:barrier_regression_test>;${MPIEXEC_POSTFLAGS};-mode;zerohang;-ll:cpu;2;-logfile;stderr"
          -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_fatal.cmake
)
set_tests_properties(
  barrier_regression_zerohang
  PROPERTIES TIMEOUT 300 RESOURCE_LOCK "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>"
)
list(APPEND _integ_extra_tests barrier_regression_zerohang)

# Rules that are enforced by REFUSING an illegal program.  These run through
#  expect_fatal.cmake rather than WILL_FAIL: the process dies by abort(), and
#  WILL_FAIL does not invert a signal death unless a launcher happens to
#  convert it first.  expect_fatal also requires the EXPECTED fatal, so a
#  death for an unrelated reason fails the test - see its header.
add_test(
  NAME barrier_regression_redbig
  COMMAND ${CMAKE_COMMAND}
          "-DREACHED=redbig: arriving with count="
          "-DFORBID=redbig: FAIL"
          "-DEXPECT=barrier arrive(count > INT_MAX) with a reduction value"
          "-DCMD=${TEST_COMMAND_PREFIX};$<TARGET_FILE:barrier_regression_test>;${MPIEXEC_POSTFLAGS};-mode;redbig;-ll:cpu;2;-logfile;stderr"
          -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_fatal.cmake
)
set_tests_properties(
  barrier_regression_redbig
  PROPERTIES TIMEOUT 300 RESOURCE_LOCK
             "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>"
)
list(APPEND _integ_extra_tests barrier_regression_redbig)

# RULINGS.md N2: an expected arrival count above UINT32_MAX is ILLEGAL, under
#  any ordering of alterations.  This replaces the 'oversized' and 'ovshift'
#  probes, which raised the count past 2^32 and expected the barrier to keep
#  working with the raising node EXCLUDED from the plan.  That mechanism is
#  deleted - it was the source of R7-01, R8-01 and R9-01, each one a further
#  test that had not been told about the excluded share - so the rule is now
#  enforced by refusing the program instead of by accommodating it.
#
#  EXPECT pins the N2 message specifically: the raise is chained so that it is
#  a legal shape under A2 and violates nothing except the limit, which means a
#  death for any other reason is a different bug and must fail this test.
add_test(
  NAME barrier_regression_overmax
  COMMAND ${CMAKE_COMMAND}
          "-DREACHED=overmax: raising the expected count to"
          "-DFORBID=overmax: FAIL"
          "-DEXPECT=barrier arrival count driven above UINT32_MAX"
          "-DCMD=${TEST_COMMAND_PREFIX};$<TARGET_FILE:barrier_regression_test>;${MPIEXEC_POSTFLAGS};-mode;overmax;-ll:cpu;2;-logfile;stderr"
          -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_fatal.cmake
)
set_tests_properties(
  barrier_regression_overmax
  PROPERTIES TIMEOUT 300 RESOURCE_LOCK
             "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>"
)
list(APPEND _integ_extra_tests barrier_regression_overmax)

# A reduction SIZE with a NULL VALUE must be refused, not crash.  Round 10 found
#  this SIGSEGVing in every build: bytedup() guards a zero length and then
#  memcpy's, so a non-zero size with a null pointer copies from null.  It needs
#  an UNTRIGGERED precondition to reproduce - an inline arrival consumes the
#  value without duplicating it - which is why no existing probe found it.
#
#  EXPECT pins the message: a crash and a refusal are both non-zero exits, and
#  the whole point of the fix is that this one is a refusal.
add_test(
  NAME barrier_regression_nullval
  COMMAND ${CMAKE_COMMAND}
          "-DREACHED=nullval: arriving with a reduction size of 8"
          "-DFORBID=nullval: FAIL"
          "-DEXPECT=reduction size but no value"
          "-DCMD=${TEST_COMMAND_PREFIX};$<TARGET_FILE:barrier_regression_test>;${MPIEXEC_POSTFLAGS};-mode;nullval;-ll:cpu;2;-logfile;stderr"
          -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_fatal.cmake
)
set_tests_properties(
  barrier_regression_nullval
  PROPERTIES TIMEOUT 300 RESOURCE_LOCK
             "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>"
)
list(APPEND _integ_extra_tests barrier_regression_nullval)

# event.h: create_barrier()'s count MUST BE POSITIVE.  The rule was written in
#  round 6 and 'bigcount -variant 6' was written to check it, but the runtime
#  never enforced it and the variant was never registered - so an in-tree probe
#  for a documented rule sat in the tree, unrun, while the rule went unenforced.
add_test(
  NAME barrier_regression_zerocreate
  COMMAND ${CMAKE_COMMAND}
          "-DREACHED=zerocreate: creating a barrier with a zero arrival count"
          "-DFORBID=zerocreate: FAIL"
          "-DEXPECT=barrier created with a zero arrival count"
          "-DCMD=${TEST_COMMAND_PREFIX};$<TARGET_FILE:barrier_regression_test>;${MPIEXEC_POSTFLAGS};-mode;zerocreate;-ll:cpu;2;-logfile;stderr"
          -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_fatal.cmake
)
set_tests_properties(
  barrier_regression_zerocreate
  PROPERTIES TIMEOUT 300 RESOURCE_LOCK
             "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>"
)
list(APPEND _integ_extra_tests barrier_regression_zerocreate)

# Rule 9 AT THE TRIGGER.  zerocount covers the apply-time half (the next
#  generation to trigger); this covers the half that decides for a FUTURE
#  generation, which apply time deliberately lets pass.  Deleting the
#  trigger-time check left every other in-tree test green.
add_test(
  NAME barrier_regression_futzero
  COMMAND ${CMAKE_COMMAND}
          "-DREACHED=futzero: gen 3 expects 0 while gens 1-2 still run"
          "-DFORBID=futzero: FAIL"
          "-DEXPECT=barrier arrival count driven to zero or below"
          "-DCMD=${TEST_COMMAND_PREFIX};$<TARGET_FILE:barrier_regression_test>;${MPIEXEC_POSTFLAGS};-mode;futzero;-ll:cpu;2;-logfile;stderr"
          -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_fatal.cmake
)
set_tests_properties(
  barrier_regression_futzero
  PROPERTIES TIMEOUT 300 RESOURCE_LOCK
             "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>"
)
list(APPEND _integ_extra_tests barrier_regression_futzero)

# Rule 9: an alteration may not drive the expected arrival count to zero or
#  below - another refusal, so another test that passes only when the run
#  fails.
add_test(
  NAME barrier_regression_zerocount
  COMMAND ${CMAKE_COMMAND}
          "-DREACHED=zerocount: altering -1"
          "-DFORBID=zerocount: FAIL"
          "-DEXPECT=the next generation to trigger"
          "-DCMD=${TEST_COMMAND_PREFIX};$<TARGET_FILE:barrier_regression_test>;${MPIEXEC_POSTFLAGS};-mode;zerocount;-ll:cpu;2;-logfile;stderr"
          -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_fatal.cmake
)
set_tests_properties(
  barrier_regression_zerocount
  PROPERTIES TIMEOUT 300 RESOURCE_LOCK
             "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>"
)
list(APPEND _integ_extra_tests barrier_regression_zerocount)

# G11-07 / M-31 - FIVE DETECTED INTERFACE MISUSES, each of which must be a
#  log_barrier.fatal() and an abort() in EVERY build.  All five were a bare
#  assert() or no check at all before round 11, so under -DNDEBUG each one
#  corrupted state silently: a generation-0 handle read out-of-bounds heap
#  memory and reported a triggered result; a non-owner generation-0 alteration
#  killed the OWNER tens of milliseconds later in another process; a user event
#  passed to get_previous_phase() came back as the same event with its low bits
#  decremented; and one passed to arrive() indexed the barrier table with bits
#  from an event id.
#
#  One test per misuse, because each ends the process, and expect_fatal.cmake
#  rather than WILL_FAIL for the reason recorded above: WILL_FAIL does not
#  invert a signal death and scores an exit-77 SKIP as a pass.  The REACHED pin
#  is a line the probe prints BEFORE the fatal call, so a build that dies on the
#  way there fails instead of passing; the EXPECT pin is the fatal's own text,
#  so a death for any other reason fails too.
#
#  THESE RUN ON ONE RANK ON PURPOSE.  Every one of the checks is made before the
#  handle is looked up or any message is sent, which is the whole point - the
#  call fails where the caller is.  A rank count would add nothing.
#  THE EXPECT PIN MUST BE A STRING ONLY THE FATAL PRINTS.  The first version of
#  these three used "on a handle naming generation 0", which is also in the
#  probe's own pre-fatal printf - so REACHED and EXPECT were satisfied by the
#  SAME line, before the call under test, and deleting the generation-0 check
#  outright would have left the test GREEN: the call falls through to the
#  triggered-generation test, which aborts with a different message, FORBID is
#  absent, and EXPECT matches the probe's own stdout.  That is exactly the
#  failure expect_fatal.cmake's EXPECT pin exists to prevent (the futzero
#  precedent in its own comment block), found by a hostile read.  "generations
#  are 1-based" appears in the two fatals and in nothing the probes print.
set(_barrier_fatal_iface
    "gen0alter|gen0alter: altering +1|generations are 1-based"
    "gen0arrive|gen0arrive: arriving on a handle|generations are 1-based"
    "gen0result|gen0result: get_result on a handle|generations are 1-based"
    "gen0advance|gen0advance: advancing a handle|generations are 1-based"
    "gen0destroy|gen0destroy: destroying on a handle|generations are 1-based"
    "evprev|evprev: user event|is not a barrier"
    "evarrive|evarrive: user event|not a barrier handle"
)
foreach(_f IN LISTS _barrier_fatal_iface)
  string(REPLACE "|" ";" _fparts "${_f}")
  list(GET _fparts 0 _fmode)
  list(GET _fparts 1 _freached)
  list(GET _fparts 2 _fexpect)
  add_test(
    NAME barrier_regression_${_fmode}
    COMMAND
      ${CMAKE_COMMAND} "-DREACHED=${_freached}" "-DFORBID=${_fmode}: FAIL"
      "-DEXPECT=${_fexpect}"
      "-DCMD=${TEST_COMMAND_PREFIX};$<TARGET_FILE:barrier_regression_test>;${MPIEXEC_POSTFLAGS};-mode;${_fmode};-ll:cpu;2;-logfile;stderr"
      -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_fatal.cmake
  )
  set_tests_properties(
    barrier_regression_${_fmode}
    PROPERTIES TIMEOUT 300 RESOURCE_LOCK "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>"
  )
  list(APPEND _integ_extra_tests barrier_regression_${_fmode})
endforeach()

# D7's per-node arrival ceiling is UNREACHABLE BY A LEGAL PROGRAM, so its
#  probe is retired rather than repaired.  RULINGS.md N2 caps a generation's
#  expected count at UINT32_MAX, and a node's arrivals for one generation
#  cannot exceed the expected count without over-arriving, which is illegal
#  already - so no conforming program gets within 2^14 of the 2^46 ceiling.
#
#  The probe said as much itself: it had to "RAISE 'expected' ABOVE THE
#  CEILING FIRST, so that the over-arrival check cannot be what aborts",
#  which is precisely the raise N2 now refuses.  It therefore died on N2
#  instead of on the ceiling and failed its EXPECT pin, which is the harness
#  working - the message it pinned is no longer the reason the program dies.
#
#  check_node_ceiling_locked and check_pool_ceiling_locked are KEPT as
#  defence in depth against a program that over-arrives without being caught.
#  They are cheap and they guard an overflow, but nothing in-tree can reach
#  them now, and a future probe for them would have to be an illegal program.

# NOT REGISTERED HERE: the mechanism modes (gateswb, ownerchain, gatewin,
#  gatherconv, latedec, gatephase) and barrier_scale_test's own
#  P_SLACK / P_HANDOFF phases need enough ranks to build a RELAY, which is 6 at
#  radix 2.  CI runners put every rank on one small machine, so at 6 the ranks
#  are not really distributed and the cost outruns the coverage.  They are run
#  on a real multi-node cluster instead; 'barrier_regression_test list' prints
#  each mode's minimum rank count, and every mode is exercised there at exactly
#  that minimum.
#
#  THE SENTENCE THAT USED TO END THIS PARAGRAPH IS NO LONGER TRUE and is
#  corrected rather than deleted, because it was cited as a reason not to try:
#  it said "what runs here is the subset that reaches its target at 2 ranks",
#  and claimed that registering anything at more "failed every CI config that
#  has a launcher, in 0.02s - the launcher refused to start them".  That 0.02s
#  refusal was 'prte-rmaps-base:alloc-error', an OVERSUBSCRIPTION refusal with a
#  portable fix (the MCA variables in _barrier_mr_env above), not a limit of the
#  runners.  The barrier_regression_mr_* probes registered above run at
#  BARRIER_MULTIRANK_RANKS = 4 on every CI config that has both a launcher and a
#  network module, and were measured at 4, 6 and 8 before being registered.

add_integration_test(taskreg "${REALM_TEST_DIR}/taskreg.cc")
add_integration_test(idcheck "${REALM_TEST_DIR}/idcheck.cc")
add_integration_test(inst_reuse "${REALM_TEST_DIR}/inst_reuse.cc")
set(transpose_ARGS -unit_test 1) # Run short test
add_integration_test(transpose "${REALM_TEST_DIR}/transpose.cc")
set(proc_group_ARGS -ll:cpu 4)
add_integration_test(proc_group "${REALM_TEST_DIR}/proc_group.cc")
add_integration_test(deppart "${REALM_TEST_DIR}/deppart.cc")
# Use one partitioning worker so the local approximate image runs before a
# deferred sparse target is populated. A dense target builds the tester inline.
set(empty_preimage_ARGS
    -ll:bgwork
    1
    -ll:bgnuma
    0
    -ll:cpu_bgwork
    0
    -ll:util_bgwork
    0
    -dp:workers
    0
    -dp:inline_ok
    1
)
add_integration_test(empty_preimage "${REALM_TEST_DIR}/empty_preimage.cc")
set_tests_properties(empty_preimage PROPERTIES TIMEOUT 120)
set(scatter_ARGS -p1 2 -p2 2)
add_integration_test(scatter "${REALM_TEST_DIR}/scatter.cc")
set(proc_group_ARGS -ll:cpu 4)
add_integration_test(event_subscribe "${REALM_TEST_DIR}/event_subscribe.cc")
set(compqueue_ARGS -ll:cpu 4 -timeout 120)
add_integration_test(compqueue "${REALM_TEST_DIR}/compqueue.cc")
add_integration_test(test_nodeset "${REALM_TEST_DIR}/test_nodeset.cc")
add_integration_test(subgraphs "${REALM_TEST_DIR}/subgraphs.cc")
add_integration_test(large_tls "${REALM_TEST_DIR}/large_tls.cc")
add_integration_test(stack_guard "${REALM_TEST_DIR}/stack_guard.cc")
add_integration_test(memmodel "${REALM_TEST_DIR}/memmodel.cc")
add_integration_test(coverings "${REALM_TEST_DIR}/coverings.cc")
set(alltoall_ARGS -ll:csize 1024)
add_integration_test(alltoall "${REALM_TEST_DIR}/alltoall.cc")
# The only place the ActiveMessage chunked send path is reachable: the unit tests run on
# the loopback network, whose max_payload_size() is SIZE_MAX, so chunked mode never
# engages there.  This needs the internals (activemsg.h) as well as real ranks, so it
# links realm_obj the way the unit tests do rather than the public Realm::Realm, while
# still joining _integ_list to pick up the launcher below.
add_executable(actmsg_large_payload "${REALM_TEST_DIR}/actmsg_large_payload.cc")
target_link_libraries(
  actmsg_large_payload PRIVATE realm_obj ${REALM_LIBRARIES} ${REALM_EXTRA_OBJS}
)
add_test(NAME actmsg_large_payload
         COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:actmsg_large_payload>
                 ${MPIEXEC_POSTFLAGS} ${actmsg_large_payload_ARGS}
)
set_property(
  TEST actmsg_large_payload PROPERTY RESOURCE_LOCK
                                     $<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>
)
list(APPEND _integ_list actmsg_large_payload)
# Two ranks never relay: a multicast with a single remote target goes to it directly.
#  Six is the smallest rank count at which the default radix (4) sends part of the
#  target set through a relay, which reassembles the chunked envelope and fragments it
#  again for its own subtree.  That is the path an over-budget header or a wire-format
#  regression would break, and the unit tests' simulated network cannot see it, so run
#  the same test once more at that size wherever there is a launcher.
if(MPIEXEC_EXECUTABLE)
  add_test(
    NAME actmsg_large_payload_relay
    COMMAND
      ${CMAKE_TEST_LAUNCHER} ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 6 ${MPIEXEC_PREFLAGS}
      $<TARGET_FILE:actmsg_large_payload> ${MPIEXEC_POSTFLAGS} ${actmsg_large_payload_ARGS}
  )
  set_property(
    TEST actmsg_large_payload_relay PROPERTY RESOURCE_LOCK
                                             $<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>
  )
  list(APPEND _integ_list actmsg_large_payload_relay)
endif()
add_integration_test(realm_reinit "${REALM_TEST_DIR}/realm_reinit.cc")
# Large and fragmented active message payloads between real ranks.  Uses the internals
#  (activemsg.h), so it links realm_obj the way the unit tests do rather than the public
#  Realm::Realm, but otherwise joins the integration tests (and their launcher).
add_executable(actmsg_chunking "${REALM_TEST_DIR}/actmsg_chunking.cc")
target_link_libraries(actmsg_chunking PRIVATE realm_obj ${REALM_LIBRARIES} ${REALM_EXTRA_OBJS})
# global task registration needs the task's symbol in the dynamic symbol table
set_target_properties(actmsg_chunking PROPERTIES ENABLE_EXPORTS TRUE)
set(actmsg_chunking_ARGS -ll:cpu 3)
add_test(NAME actmsg_chunking COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:actmsg_chunking>
                                      ${MPIEXEC_POSTFLAGS} ${actmsg_chunking_ARGS}
)
set_property(TEST actmsg_chunking PROPERTY RESOURCE_LOCK $<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>)
set_tests_properties(actmsg_chunking PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 240)
if(REALM_USE_UCX)
  add_dependencies(actmsg_chunking realm_ucp_bootstrap_mpi)
endif()
list(APPEND _integ_list actmsg_chunking)
if(REALM_USE_GASNETEX)
  # Exercise fragmentation even when the conduit normally supports large messages.
  add_test(NAME actmsg_chunking_small_medium
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:actmsg_chunking> ${MPIEXEC_POSTFLAGS}
                   ${actmsg_chunking_ARGS} -gex:maxmed 1024
  )
  set_tests_properties(
    actmsg_chunking_small_medium
    PROPERTIES RESOURCE_LOCK "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}>" SKIP_RETURN_CODE 77
               TIMEOUT 240
  )
  # _integ_extra_tests, NOT _integ_list: this name is not a target, and the
  #  'check' target depends on _integ_list by name (R6-07).  main's formatting
  #  is adopted here; main's list is not.
  list(APPEND _integ_extra_tests actmsg_chunking_small_medium)
endif()
set(sparse_construct_ARGS -verbose)
add_integration_test(sparse_construct "${REALM_TEST_DIR}/sparse_construct.cc")
add_integration_test(extres_alias "${REALM_TEST_DIR}/extres_alias.cc")
add_integration_test(reservations "${REALM_TEST_DIR}/reservations.cc")
set(machine_queries_ARGS -ll:cpu 4 -ll:util 2)
add_integration_test(machine_queries "${REALM_TEST_DIR}/machine_queries.cc")
# the same checks with the shared query cache disabled, so the uncached query
# paths (walks of the machine model) are exercised too; the two must agree everywhere
add_test(NAME machine_queries_nocache
         COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:machine_queries> ${MPIEXEC_POSTFLAGS}
                 ${machine_queries_ARGS} -ll:machine_query_cache 0
)
set_property(
  TEST machine_queries_nocache PROPERTY RESOURCE_LOCK $<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}
                                        ${machine_queries_RESOURCE_LOCK}>
)
# a test without an executable of its own: gets the test properties below, but
# must not appear in the dependency list of the check target
list(APPEND _integ_extra_tests machine_queries_nocache)
set(machine_config_test_ARGS
    -test_args
    1
    -ll:cpu
    4
    -ll:util
    2
    -ll:io
    1
    -ll:csize
    16
    -ll:stacksize
    4
    -ll:pin_util
    1
    -ll:ext_sysmem
    0
    -ll:rsize
    2
    -ll:nsize
    2
    -ll:ncsize
    1
    -ll:ncpu
    1
    -numa:pin
)
if(TEST_USE_GPU)
  list(
    APPEND
    machine_config_test_ARGS
    -ll:gpu
    1
    -ll:fsize
    1024
    -ll:zsize
    8
    -ll:ib_fsize
    16
    -ll:ib_zsize
    32
    -ll:msize
    64
    -ll:streams
    2
    -ll:d2d_streams
    2
    -ll:p2p_streams
    2
    -ll:hd_streams
    3
  )
  if(REALM_USE_CUDA)
    list(
      APPEND
      machine_config_test_ARGS
      -cuda:dynfb
      1
      -cuda:dynfb_max
      128
      -cuda:host_copy_blocks_per_sm
      1
    )
  endif()
  if(REALM_USE_HIP)
    list(
      APPEND
      machine_config_test_ARGS
      -hip:dynfb
      1
      -hip:dynfb_max
      128
      -hip:host_copy_blocks
      8
    )
  endif()
endif()
if(REALM_USE_OPENMP)
  list(
    APPEND
    machine_config_test_ARGS
    -ll:ocpu
    1
    -ll:othr
    2
    -ll:onuma
    0
    -ll:ostack
    4
  )
endif()
if(REALM_USE_PYTHON)
  list(APPEND machine_config_test_ARGS -ll:py 1 -ll:pystack 4)
endif()
add_integration_test(machine_config_test "${REALM_TEST_DIR}/machine_config_test.cc")
# the same test again, but configured through the typed module config structs
#  rather than the command line (see test_args in machine_config_test.cc)
add_test(NAME machine_config_test_typed
         COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:machine_config_test>
                 ${MPIEXEC_POSTFLAGS} -test_args 2
)
set_property(
  TEST machine_config_test_typed
  PROPERTY RESOURCE_LOCK $<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK}
           ${machine_config_test_RESOURCE_LOCK}>
)
list(APPEND _integ_extra_tests machine_config_test_typed)
add_integration_test(rsrv_acquire_poisoned "${REALM_TEST_DIR}/rsrv_acquire_poisoned.cc")
add_integration_test(refcount_image_test "${REALM_TEST_DIR}/refcount_image_test.cc")
set(inst_chain_redistrict_ARGS -i 2)
add_integration_test(inst_chain_redistrict "${REALM_TEST_DIR}/inst_chain_redistrict.cc")
add_integration_test(refcount_preimage_test "${REALM_TEST_DIR}/refcount_preimage_test.cc")
add_integration_test(
  test_profiling "${REALM_TEST_DIR}/test_profiling.cc"
  "$<$<BOOL:TEST_USE_GPU>:${REALM_TEST_DIR}/test_profiling_gpu.cu>"
)
add_integration_test(
  memspeed "${REALM_TEST_DIR}/memspeed.cc"
  "$<$<BOOL:TEST_USE_GPU>:${REALM_TEST_DIR}/memspeed_gpu.cu>"
)
target_link_libraries(memspeed ${TEST_GPU_LIBS})
set(simple_reduce_ARGS -all)
if(REALM_USE_HIP AND TEST_USE_GPU)
  # HIP variant: hipLaunchKernel accepts host-side void* pointers directly,
  # so the kernel registration works correctly even with shared libs.
  add_integration_test(
    simple_reduce "${REALM_TEST_DIR}/simple_reduce.cc" "${REALM_TEST_DIR}/simple_reduce_gpu.hip"
  )
  set_source_files_properties("${REALM_TEST_DIR}/simple_reduce_gpu.hip" PROPERTIES LANGUAGE HIP)
  # Test that reductions fall back to the basic stride loop when only the 4
  # basic kernels are registered (advanced/transpose slots remain null).
  set(hip_reduce_basic_ARGS -ll:gpu 1)
  set(hip_reduce_basic_RESOURCE_LOCK gpu)
  add_integration_test(
    hip_reduce_basic "${REALM_TEST_DIR}/hip_reduce_basic.cc"
    "${REALM_TEST_DIR}/hip_reduce_basic.hip"
  )
  set_source_files_properties("${REALM_TEST_DIR}/hip_reduce_basic.hip" PROPERTIES LANGUAGE HIP)
  set_target_properties(hip_reduce_basic PROPERTIES ENABLE_EXPORTS TRUE)
elseif(NOT BUILD_SHARED_LIBS OR NOT REALM_ENABLE_HIP)
  # simple_reduce registers a kernel with the runtime, but uses a different instance of the runtime
  # than in librealm.so, which causes an "invalid device function" error.  This has been solved in
  # the CUDA module but not for HIP + shared libs.
  add_integration_test(
    simple_reduce "${REALM_TEST_DIR}/simple_reduce.cc"
    "$<$<BOOL:TEST_USE_GPU>:${REALM_TEST_DIR}/simple_reduce_gpu.cu>"
  )
endif()
add_integration_test(
  multiaffine "${REALM_TEST_DIR}/multiaffine.cc"
  "$<$<BOOL:TEST_USE_GPU>:${REALM_TEST_DIR}/multiaffine_gpu.cu>"
)
target_link_libraries(multiaffine ${TEST_GPU_LIBS})
if(TEST_USE_GPU)
  if(REALM_USE_CUDA)
    set(cuda_memcpy_test_ARGS
        -ll:gpu
        1
        -sparse
        64
        -gap
        0
        -chunks
        32
        -test-sparse
        -rects
        8
        -verify
    )
    set(cuda_memcpy_test_RESOURCE_LOCK gpu)
    add_integration_test(cuda_memcpy_test "${REALM_TEST_DIR}/cuda_memcpy_test.cc")
    set(cuda_scatter_test_ARGS -ll:gpu 1)
    set(cuda_scatter_test_RESOURCE_LOCK gpu)
    add_integration_test(cuda_scatter_test "${REALM_TEST_DIR}/cuda_scatter_test.cc")
    set(test_cuhook_ARGS -ll:gpu 1)
    set(test_cuhook_RESOURCE_LOCK gpu)
    add_integration_test(
      test_cuhook "${REALM_TEST_DIR}/test_cuhook.cc" "${REALM_TEST_DIR}/test_cuhook_gpu.cu"
    )
    target_link_libraries(cuda_memcpy_test CUDA::cudart)
    target_link_libraries(cuda_scatter_test CUDA::cudart)
    target_link_libraries(test_cuhook CUDA::cudart)
    set(cuda_reduce_basic_ARGS -ll:gpu 1)
    set(cuda_reduce_basic_RESOURCE_LOCK gpu)
    add_integration_test(
      cuda_reduce_basic "${REALM_TEST_DIR}/cuda_reduce_basic.cc"
      "${REALM_TEST_DIR}/cuda_reduce_basic_gpu.cu"
    )
    target_link_libraries(cuda_reduce_basic CUDA::cudart)
    set(multifield_transfer_ARGS -ll:gpu 1)
    set(multifield_transfer_RESOURCE_LOCK gpu)
    add_integration_test(multifield_transfer "${REALM_TEST_DIR}/multifield_transfer.cc")
    target_link_libraries(multifield_transfer CUDA::cudart)
  endif()
  set(transpose_test_gpu_ARGS -ll:gpu 1)
  set(transpose_test_gpu_RESOURCE_LOCK gpu)
  add_integration_test(transpose_test_gpu "${REALM_TEST_DIR}/transpose_test_gpu.cc")
  target_link_libraries(transpose_test_gpu ${TEST_GPU_LIBS})
  # GPU transposes of padded arrays of structures, and of rows wider than a kernel tile
  set(gpu_transpose_padded_ARGS -ll:gpu 1)
  set(gpu_transpose_padded_RESOURCE_LOCK gpu)
  add_integration_test(gpu_transpose_padded "${REALM_TEST_DIR}/gpu_transpose_padded.cc")
  set_tests_properties(gpu_transpose_padded PROPERTIES SKIP_RETURN_CODE 77)
  set(task_stream_ARGS -ll:gpu 1)
  set(task_stream_RESOURCE_LOCK gpu)
  add_integration_test(
    task_stream "${REALM_TEST_DIR}/task_stream.cc" "${REALM_TEST_DIR}/task_stream_gpu.cu"
  )
  target_link_libraries(task_stream ${TEST_GPU_LIBS})
  # randomly shaped copies through the affine copy kernels: with the default grids, with
  #  host copies at a one-block grid, and with row pitches on both sides of 2^26 bytes
  set(gpu_copy_shapes_ARGS -ll:gpu 1 -ll:fsize 256 -ll:csize 256)
  set(gpu_copy_shapes_RESOURCE_LOCK gpu)
  add_integration_test(gpu_copy_shapes "${REALM_TEST_DIR}/gpu_copy_shapes.cc")
  if(REALM_USE_CUDA)
    set(gpu_copy_shapes_host_cap -cuda:host_copy_blocks_per_sm 1)
  else()
    set(gpu_copy_shapes_host_cap -hip:host_copy_blocks 1)
  endif()
  add_test(NAME gpu_copy_shapes_host_cap
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:gpu_copy_shapes> ${MPIEXEC_POSTFLAGS}
                   ${gpu_copy_shapes_ARGS} -seed 2 ${gpu_copy_shapes_host_cap}
  )
  add_test(NAME gpu_copy_shapes_large
           COMMAND ${TEST_COMMAND_PREFIX} $<TARGET_FILE:gpu_copy_shapes> ${MPIEXEC_POSTFLAGS}
                   -ll:gpu 1 -ll:fsize 1024 -ll:csize 1024 -cases 0 -large 1
  )
  set_tests_properties(gpu_copy_shapes PROPERTIES SKIP_RETURN_CODE 77)
  set_tests_properties(
    gpu_copy_shapes_host_cap gpu_copy_shapes_large
    PROPERTIES RESOURCE_LOCK "$<REMOVE_DUPLICATES:${TEST_RESOURCE_LOCK};gpu>" SKIP_RETURN_CODE 77
               TIMEOUT 600
  )
  list(APPEND _integ_extra_tests gpu_copy_shapes_host_cap gpu_copy_shapes_large)
  # two GPU processors may not share a device: naming one twice in -ll:gpu_ids must
  #  abort, which takes a wrapper to check (see expect_fatal.cmake)
  add_executable(gpu_ids_alias "${REALM_TEST_DIR}/gpu_ids_alias.cc")
  target_link_libraries(gpu_ids_alias Realm::Realm)
  if(REALM_USE_UCX)
    add_dependencies(gpu_ids_alias realm_ucp_bootstrap_mpi)
  endif()
  add_test(
    NAME gpu_ids_alias
    COMMAND
      ${CMAKE_COMMAND} "-DEXPECTED_OUTPUT=duplicate (cuda|hip) device id" -P
      "${REALM_TEST_DIR}/expect_fatal.cmake" -- ${TEST_COMMAND_PREFIX} $<TARGET_FILE:gpu_ids_alias>
      ${MPIEXEC_POSTFLAGS} -ll:gpu 2 -ll:gpu_ids 0,0
  )
  set_tests_properties(gpu_ids_alias PROPERTIES RESOURCE_LOCK "${TEST_RESOURCE_LOCK}")
  list(APPEND _integ_list gpu_ids_alias)
endif()

#### C API tests
add_integration_test(c_runtime "${REALM_TEST_DIR}/c/test_runtime.cc")
add_integration_test(c_processor_query "${REALM_TEST_DIR}/c/test_processor_query.cc")
add_integration_test(c_memory_query "${REALM_TEST_DIR}/c/test_memory_query.cc")
add_integration_test(c_event "${REALM_TEST_DIR}/c/test_event.cc")
add_integration_test(c_inst "${REALM_TEST_DIR}/c/test_c_inst.cc")
# TODO(weiwu): designated initializers require c++20, should be removed
target_compile_features(c_inst PUBLIC cxx_std_20)

add_integration_test(c_external_inst "${REALM_TEST_DIR}/c/test_c_external_inst.cc")
# TODO(weiwu): test crashes on windows
if(WIN32)
  set_property(TEST c_external_inst PROPERTY DISABLED TRUE)
endif()
# TODO(weiwu): designated initializers require c++20, should be removed
target_compile_features(c_external_inst PUBLIC cxx_std_20)
target_link_libraries(c_external_inst ${TEST_GPU_LIBS})

add_integration_test(c_event_poisoned "${REALM_TEST_DIR}/c/test_event_poisoned.cc")
set(c_barrier_ARGS -ll:cpu 2)
add_integration_test(c_barrier "${REALM_TEST_DIR}/c/test_barrier.cc")
set(c_barrier_c_ARGS -ll:cpu 2)
add_integration_test(c_barrier_c "${REALM_TEST_DIR}/c/test_barrier_c.c")

if(REALM_USE_CUDA OR REALM_USE_HIP)
  set(gpu_ipc_streams_ARGS -ll:p2p_streams 3)
  add_integration_test(gpu_ipc_streams "${REALM_TEST_DIR}/gpu_ipc_streams.cc")
  target_link_libraries(gpu_ipc_streams ${TEST_GPU_LIBS} $<TARGET_NAME_IF_EXISTS:CUDA::cuda_driver>)
  if(REALM_USE_CUDA)
    target_include_directories(gpu_ipc_streams PRIVATE ${CUDAToolkit_CUPTI_INCLUDE_DIR})
  endif()
  set_tests_properties(gpu_ipc_streams PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(REALM_USE_CUDA)
  target_link_libraries(
    machine_config_test ${TEST_GPU_LIBS} $<TARGET_NAME_IF_EXISTS:CUDA::cuda_driver>
  )
endif()
target_link_libraries(test_profiling ${TEST_GPU_LIBS})
if(REALM_USE_LIBDL)
  target_link_libraries(taskreg ${CMAKE_DL_LIBS})
endif()

# These executables use global registration and require -rdynamic to be set in order to retrieve the symbol name and offset
set_target_properties(taskreg PROPERTIES ENABLE_EXPORTS TRUE)
set_target_properties(scatter PROPERTIES ENABLE_EXPORTS TRUE)
if(REALM_USE_CUDA)
  set_target_properties(cuda_scatter_test PROPERTIES ENABLE_EXPORTS TRUE)
  set_target_properties(cuda_reduce_basic PROPERTIES ENABLE_EXPORTS TRUE)
endif()

set_tests_properties(
  ${_integ_list} ${_integ_extra_tests} PROPERTIES PROCESSORS ${TEST_PROCESSORS} ENVIRONMENT
                                                  "${TEST_ENV}" LABELS "integration"
)

# ... AND THEN CORRECT THE RANK COUNT FOR THE ONES THAT DO NOT USE IT (round 11,
#  G11-04).  The multi-rank barrier probes run on BARRIER_MULTIRANK_RANKS and
#  not on TEST_PROCESSORS - that is the whole point of their own cache variable -
#  so the blanket PROCESSORS above told ctest each of them occupies two slots
#  when it occupies four.  'ctest -j' then runs more of them at once than the
#  machine has cores, and every one of these probes fails by HANGING, which is
#  precisely what an oversubscribed runner makes a healthy run look like.  This
#  override comes AFTER the blanket call because the last writer wins.
#
#  REALM_TEST_EXPECTED_RANKS in ${TEST_ENV} is also wrong for them, and is left
#  alone deliberately: only rank_count_check reads it, and these probes judge
#  their own rank count against the 'min_ranks' column of their own mode table,
#  exiting 77 when the run is too small.  Anything added to
#  barrier_regression_test that reads it has to fix this too.
if(_barrier_mr_tests)
  set_tests_properties(
    ${_barrier_mr_tests} PROPERTIES PROCESSORS ${BARRIER_MULTIRANK_RANKS}
  )
endif()

string(REPLACE ";" " " TEST_ARGS "${TEST_ARGS}")

if(MSVC)
  set_tests_properties(
    ${_integ_list} ${_integ_extra_tests}
    PROPERTIES
      ENVIRONMENT_MODIFICATION
      "REALM_DEFAULT_ARGS=string_prepend:${TEST_ARGS} ;PATH=path_list_append:${TEST_LIB_PATH}"
  )
else()
  set_tests_properties(
    ${_integ_list} ${_integ_extra_tests}
    PROPERTIES
      ENVIRONMENT_MODIFICATION
      "REALM_DEFAULT_ARGS=string_prepend:${TEST_ARGS} ;LD_LIBRARY_PATH=path_list_append:${TEST_LIB_PATH}"
  )
endif()

if(TEST actmsg_large_payload_relay)
  # 6 ranks rather than TEST_PROCESSORS.  A single CI host has fewer cores than that, so
  #  let Open MPI oversubscribe its slots (the 4.x and the 5.x spelling); other launchers
  #  ignore both variables.
  set_tests_properties(actmsg_large_payload_relay PROPERTIES PROCESSORS 6 TIMEOUT 240)
  set_property(
    TEST actmsg_large_payload_relay
    APPEND
    PROPERTY ENVIRONMENT_MODIFICATION "REALM_TEST_EXPECTED_RANKS=set:6"
             "OMPI_MCA_rmaps_base_oversubscribe=set:1"
             "PRTE_MCA_rmaps_default_mapping_policy=set::oversubscribe"
  )
endif()

#endregion

#region GDB Script Tests
# realm-gdb.py is only embedded in librealm for Debug and RelWithDebInfo
# builds on ELF platforms (see src/CMakeLists.txt).  The tests drive a real
# gdb, so they need one, plus Python 3 for the test driver.  Off by default:
# the gdb CI jobs turn them on.
option(REALM_BUILD_GDB_TESTS "Test realm-gdb.py, if gdb is available" OFF)
if(REALM_BUILD_GDB_TESTS
   AND REALM_EMBED_GDB_SCRIPT
   AND NOT CMAKE_CROSSCOMPILING
   AND (NOT REALM_SANITIZER OR REALM_SANITIZER STREQUAL "NONE")
)
  find_program(REALM_GDB_EXECUTABLE gdb)
  find_package(Python3 COMPONENTS Interpreter)
  if(REALM_GDB_EXECUTABLE AND Python3_Interpreter_FOUND)
    add_subdirectory(gdb)
  else()
    message(STATUS "gdb or Python 3 not found: not testing realm-gdb.py")
  endif()
endif()
#endregion

add_custom_target(
  check
  DEPENDS ${_integ_list} realm_unit_tests realm_c_unit_tests
  COMMAND ${CMAKE_CTEST_COMMAND} -j --output-on-failure
)
# the barrier binaries carry tests of their own but are not integration-test
#  targets, so name them explicitly rather than through _integ_list
foreach(_bt barrier_regression_test barrier_scale_test)
  if(TARGET ${_bt})
    add_dependencies(check ${_bt})
  endif()
endforeach()
if(TARGET realm_gdb_test)
  add_dependencies(check realm_gdb_test)
endif()
