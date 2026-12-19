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
    for suite, (specfile, rows) in sorted(mod.SUITES.items()):
        text = open(os.path.join(HERE, specfile)).read()
        for row in rows:
            name, edits = row[0], row[4]
            for old, _new in edits:
                total += 1
                hits = text.count(old)
                if hits != 1:
                    bad.append((suite, name, hits, specfile))

    for suite, name, hits, specfile in bad:
        print("MISMATCH [%s] %s" % (suite, name))
        print("         %s: %d sites (want exactly 1)" % (specfile, hits))
    print("checked %d edit patterns across %d suites: %d mismatch(es)"
          % (total, len(mod.SUITES), len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
