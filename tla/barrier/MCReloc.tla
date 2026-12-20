\* Copyright 2026 Stanford University, NVIDIA Corporation
\* SPDX-License-Identifier: Apache-2.0
\*
\* Licensed under the Apache License, Version 2.0 (the "License");
\* you may not use this file except in compliance with the License.
\* You may obtain a copy of the License at
\*
\*     http://www.apache.org/licenses/LICENSE-2.0
\*
\* Unless required by applicable law or agreed to in writing, software
\* distributed under the License is distributed on an "AS IS" BASIS,
\* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
\* See the License for the specific language governing permissions and
\* limitations under the License.
----------------------------- MODULE MCReloc -----------------------------
EXTENDS BarrierArrive

\* R7-03b - THE D7 CEILING FIRES ON A PROGRAM THAT IS WITHIN ITS RIGHTS.
\*
\* A deferred arrival whose precondition lives at the owner is FORWARDED there
\* and credited to the OWNER's own local_total (R5-10(c)).  The per-node
\* ceiling is then checked against that counter, so several nodes' arrivals sum
\* against ONE node's limit.
\*
\* Here nodes 1 and 2 issue two arrivals each for generation 1 and the owner
\* issues none.  MaxPerNode is 2, so NO NODE comes close to the limit on its
\* own - but if both nodes relocate, the owner's counter reaches 4 and the
\* implementation aborts.  NodeCeilingSound states precisely that: the counter
\* may only trip on a node that actually issued that many.
\*
\* EXPECT A VIOLATION of NodeCeilingSound on the pre-fix model.  A clean run
\* here would mean the scenario does not reach the defect, not that the defect
\* is absent.
MCNodes  == {0, 1, 2}
MCOwner  == 0
MCMaxGen == 1

MCPattern ==
    [ g \in 1..1 |-> [n \in MCNodes |-> IF n = 0 THEN 0 ELSE 2] ]

NoPlan == [quota |-> 0, inplan |-> FALSE, kids |-> {}]

\* One plan.  The owner is in it and predicts the whole generation, which is
\*  what a plan built from a generation whose arrivals all relocated would
\*  look like: every arrival appears to be the owner's own.
MCPlan1 ==
    [n \in MCNodes |->
        CASE n = 0 -> [quota |-> 4, inplan |-> TRUE, kids |-> {}]
          [] OTHER  -> NoPlan ]

MCNumPlans  == 1
MCPlans     == <<MCPlan1>>
MCPlanStart == <<1>>

MCBaseCount == [g \in 1..MCMaxGen |->
                  SumFn(MCNodes, [n \in MCNodes |-> MCPattern[g][n]])]
MCAlterOps  == {}

=============================================================================
