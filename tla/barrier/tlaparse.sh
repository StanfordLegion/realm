#!/bin/bash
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

# PARSE EVERY TLA+ MODULE HERE, in seconds, before spending cluster time to
# learn the same thing.
#
# battery.py DOES catch a parse failure - it reports "ERROR rc=150 Parsing or
# semantic analysis failed" for every config that imports the broken module -
# but only after the suites ahead of it have run, and a cluster job queues
# behind whatever else is on the machine.  One imported module with a stray
# second MODULE header (the result of a 'head -16' that included the header
# line of the file it was copying from) cost exactly that: three configs failed
# to parse and the run before the import was reported as the run after it.
#
# Usage:  ./tlaparse.sh [directory]        (default: the directory it lives in)
# Env:    TLA_JAVA  - the java to use         (default: java on PATH)
#         TLA_JAR   - tla2tools.jar          (default: ./tools/tla2tools.jar)
#                     Both match battery.py, so one export covers both.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DIR=${1:-${HERE}}
J=${TLA_JAVA:-java}
command -v "${J}" >/dev/null 2>&1 || { echo "no java: set TLA_JAVA"; exit 2; }
JAR=${TLA_JAR:-${HERE}/tools/tla2tools.jar}
[[ -f "${JAR}" ]] || { echo "no tla2tools.jar at ${JAR}: set TLA_JAR"; exit 2; }

# SANY resolves EXTENDS and INSTANCE against the CURRENT DIRECTORY, so the
#  modules are parsed from a scratch copy rather than in place: a stale
#  generated .tla left beside them would otherwise be picked up silently.
T=$(mktemp -d) || exit 2
trap 'rm -rf "${T}"' EXIT
cp "${DIR}"/*.tla "${T}/" 2>/dev/null || { echo "no .tla files in ${DIR}"; exit 2; }
cd "${T}" || exit 2

# THE EXIT STATUS COUNTS, NOT ONLY THE MESSAGE (round 11, G11-09).  This used
#  to judge SANY purely by grepping its output for known error phrases, so any
#  failure that does not produce one of them - a missing jar, an unsupported
#  class version, a JVM that cannot start, an OOM, a kill - printed "ok" for
#  every module and the script exited 0.  A checker that cannot distinguish
#  "parsed cleanly" from "never ran" reports a clean sweep for a run that did
#  nothing, which is the failure this whole file exists to prevent one level
#  down.  Both tests now have to pass, and a non-zero status with no recognised
#  message is reported as its own kind of failure rather than folded into the
#  parse errors.
bad=0
broken=0
for f in *.tla; do
  out=$("${J}" -cp "${JAR}" tla2sany.SANY "${f}" 2>&1)
  rc=$?
  if echo "${out}" | grep -qiE "\*\*\*Parse Error|Fatal errors|Semantic error"; then
    printf "  FAIL  %s\n" "${f}"
    echo "${out}" | grep -iE "Parse Error|Encountered|Fatal|Semantic error|line [0-9]" \
      | head -4 | sed 's/^/        /'
    bad=$((bad + 1))
  elif [[ ${rc} -ne 0 ]]; then
    printf "  ERROR %s - SANY exited %d with no parse or semantic error in its\n" \
      "${f}" "${rc}"
    printf "        output, so this module was NOT CHECKED.  The first lines:\n"
    echo "${out}" | head -4 | sed 's/^/        /'
    broken=$((broken + 1))
  else
    printf "  ok    %s\n" "${f}"
  fi
done
echo "----"
echo "modules: $(ls *.tla | wc -l)  failing: ${bad}  not checked: ${broken}"
exit $(( (bad + broken) > 0 ))
