#!/usr/bin/env python3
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

"""Check every battery mutation pattern still matches its spec, LOCALLY.

battery.py already refuses to run when a mutation's pattern has stopped
matching - that guard is what stops a row silently testing nothing after the
spec is edited.  But it discovers the mismatch ON A COMPUTE NODE, so on a busy
cluster the answer to "did I break a pattern?" costs a queue wait, and it
arrives one pattern at a time: fix one, resubmit, wait, find the next.

This is the same check, as pure string matching, with no Java and no TLC.  It
runs in under a second and reports ALL mismatches at once.  Run it after every
spec edit, before submitting anything.

Exit status is 1 on any mismatch, so it can gate a submit script.
"""

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    path = os.path.join(HERE, "battery.py")
    spec = importlib.util.spec_from_file_location("battery", path)
    mod = importlib.util.module_from_spec(spec)
    saved = sys.argv
    sys.argv = ["battery.py", "--patterns-only"]
    try:
        spec.loader.exec_module(mod)
    except SystemExit:
        pass  # battery.py runs on import; we only want its tables
    finally:
        sys.argv = saved

    total = 0
    bad = []
    missing = []
    cached = {}

    def spec_text(specfile):
        if specfile not in cached:
            cached[specfile] = open(os.path.join(HERE, specfile)).read()
        return cached[specfile]

    def check_edits(where, name, specfile, edits):
        nonlocal total
        for old, _new in edits:
            total += 1
            hits = spec_text(specfile).count(old)
            if hits != 1:
                bad.append((where, name, hits, specfile))

    for suite, (specfile, rows) in sorted(mod.SUITES.items()):
        for row in rows:
            check_edits(suite, row[0], specfile, row[4])

    # ... AND THE SCENARIO ROWS (round 11, G11-09).  This used to walk SUITES
    #  only, and a SCENARIOS row may carry edits too - the P5 floor-expiry
    #  witness does, and it is the row that carries the whole claim that the
    #  expiry is what readmits a node.  Its pattern was therefore never checked
    #  here at all: an edit to the spec that moved the TsGated definition would
    #  have been found only by a cluster run, which is exactly the cost this
    #  script exists to avoid.
    for row in mod.SCENARIOS:
        if len(row) > 5 and row[5]:
            check_edits("scenario", row[0], row[1], row[5])

    # THE FILES EVERY ROW NAMES MUST EXIST.  A row naming a .cfg or an MC module
    #  that is not in the tree is not a row that tests something weakly - it is a
    #  row that cannot run, and battery.py discovers that on a compute node.
    #  Round 9 shipped three such rows (T9-03: "round 8's response claimed MCDip
    #  was imported and it never was").
    def want_file(where, name, fname):
        if not os.path.exists(os.path.join(HERE, fname)):
            missing.append((where, name, fname))

    #  A suite row is (name, cfg, module, expect, edits); a SCENARIOS or
    #  LIVENESS row is (name, specfile, cfg, module[, edits]).  The two shapes
    #  differ, and getting them the same way round is how the first version of
    #  this check reported 51 missing files on a tree with none.
    for suite, (specfile, rows) in sorted(mod.SUITES.items()):
        want_file(suite, "(suite spec)", specfile)
        for row in rows:
            want_file(suite, row[0], row[1])
            want_file(suite, row[0], row[2] + ".tla")
    for row in mod.SCENARIOS:
        want_file("scenario", row[0], row[1])
        want_file("scenario", row[0], row[2])
        want_file("scenario", row[0], row[3] + ".tla")
    for row in mod.LIVENESS:
        want_file("liveness", row[0], row[1])
        want_file("liveness", row[0], row[2])
        want_file("liveness", row[0], row[3] + ".tla")

    for where, name, hits, specfile in bad:
        print("MISMATCH [%s] %s" % (where, name))
        print("         %s: %d sites (want exactly 1)" % (specfile, hits))
    for where, name, fname in missing:
        print("MISSING  [%s] %s" % (where, name))
        print("         %s is not in %s" % (fname, HERE))
    print("checked %d edit patterns across %d suites, %d scenarios and %d"
          " liveness rows: %d mismatch(es), %d missing file(s)"
          % (total, len(mod.SUITES), len(mod.SCENARIOS), len(mod.LIVENESS),
             len(bad), len(missing)))
    return 1 if (bad or missing) else 0


if __name__ == "__main__":
    sys.exit(main())
