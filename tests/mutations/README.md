<!--
Copyright 2026 Stanford University, NVIDIA Corporation
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# The second arm

`barrier_arms.py` is a catalogue of deliberate defects, each paired with the
in-tree probe that must notice it.

## Why a test suite is not enough here

Every guard in the scalable arrival protocol exists because removing it
produces a *stranding*: a relay waiting on a subtree quota that no arrival can
reach, which from outside looks like a barrier that stops triggering. A test
suite answers "does the current code work". It does not answer "would anything
notice if this guard went away", and on this code the answer was repeatedly
**no**:

- a probe measured a report *rate* that recovered a few generations later for
  an unrelated reason, so both arms agreed and the fix looked unnecessary;
- a TLA+ invariant was true by definition, because the definition it was
  written in terms of was the one the mutation changed;
- a probe's primary oracle compared two zeroes, because the pair of ranks it
  moved an arrival between were siblings under one relay and the moves
  cancelled before the owner could see them;
- deleting an owner-side decline passed **every** test in the barrier
  regression suite while hanging a legal eight-rank program at generation 21.

Each of those was found by running the arm, not by reading the code. The
pattern worth carrying forward: **when two arms agree, suspect the harness
before you believe the result**, and when a number comes out exactly as
predicted, suspect the instrument.

## Using it

```
python3 tests/mutations/barrier_arms.py --check     # anchors still match?
python3 tests/mutations/barrier_arms.py --list      # arms, probes, verdicts
python3 tests/mutations/barrier_arms.py --apply nodepguard --src /path/to/copy
```

`--check` is the part that runs anywhere and the part that rots: an edit that
moves code out from under an anchor turns an arm into one that cannot be
applied, and an arm that cannot be applied is a guard with no second arm
again. Run it alongside `clang-format`, and when it fails, repair the anchor
rather than deleting the arm.

`--apply` mutates a source tree in place. Point it at a **copy** - these are
defects, and several of them hang rather than fail.

## The shape of a run

One job, two builds from the same pinned revision, the arm applied to one of
them, and the probe run against both. The verdicts belong together in the
report: a FAIL on the arm and a PASS on the clean build is the claim; a PASS on
both says the probe does not reach the guard, and a FAIL on both says the
harness is broken. `tla/barrier/battery.py` does the same thing for the TLA+
specifications, including the negative controls - a mutation that must NOT be
caught - which are the other half of the same discipline.

Probes that hang need a timeout and a report that distinguishes "the probe
said FAIL" from "the probe never launched". Both have happened, and a run that
did not launch is not a result.
