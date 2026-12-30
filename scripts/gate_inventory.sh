#!/usr/bin/env bash
# =============================================================================
# Correctness gate: compare two solver run logs (reference vs candidate) for
# EXACT cycle inventory agreement.
#
# Usage: scripts/gate_inventory.sh <reference.log> <candidate.log>
#
# Pass conditions (all required; 4-5 are solver-printed):
#   1. count >= 1000 graphs completed in both logs (same nonce sequence;
#      the solver uses the default fixed start nonce).
#   2. verify failures = 0 in both.
#   3. cycle inventory matches per graph: same set of nonces with a 42-cycle
#      and the same difficulty per nonce (nonce+difficulty pins the proof:
#      edges are a function of the graph and the cycle found). Per-nonce
#      final nedges is reported (not gated); intra-bucket atomic order is
#      nondeterministic.
#
# Logs are solver stderr+stdout captured with `2>&1 | tee <file>`.
# =============================================================================
set -uo pipefail

if [ "$#" -ne 2 ]; then
    echo "usage: $0 <reference.log> <candidate.log>" >&2
    exit 2
fi
ref="$1"; cand="$2"
for f in "$ref" "$cand"; do
    [ -f "$f" ] || { echo "gate_inventory: missing log $f" >&2; exit 2; }
done

extract() {
    # graphs solved line -> count; verify failures; "nonce N: 42-cycle verified OK, difficulty D" pairs
    local f="$1"
    local graphs
    graphs=$(grep -a -oP 'graphs solved\s+: \K[0-9]+' "$f" | tail -1)
    local fails
    fails=$(grep -a -oP 'verify failures: \K[0-9]+' "$f" | tail -1)
    local inv
    inv=$(grep -a -oP 'nonce [0-9]+: (42-cycle )?verified OK, difficulty [0-9]+' "$f" \
          | grep -a -oP 'nonce [0-9]+|difficulty [0-9]+' | paste - - | sort | uniq -c | sort -k2)
    local ncycles
    ncycles=$(grep -a -oP '42-cycles found: \K[0-9]+' "$f" | tail -1)
    printf '%s\n%s\n%s\n%s\n' "${graphs:-MISSING}" "${fails:-MISSING}" "${ncycles:-MISSING}" "$inv"
}

fail=0
ref_graphs=$(extract "$ref" | sed -n 1p)
cand_graphs=$(extract "$cand" | sed -n 1p)
ref_fails=$(extract "$ref" | sed -n 2p)
cand_fails=$(extract "$cand" | sed -n 2p)
ref_cycles=$(extract "$ref" | sed -n 3p)
cand_cycles=$(extract "$cand" | sed -n 3p)

echo "== counts =="
echo "reference: graphs=$ref_graphs cycles=$ref_cycles verify_failures=$ref_fails"
echo "candidate: graphs=$cand_graphs cycles=$cand_cycles verify_failures=$cand_fails"

# Condition 1: count >= 1000 in both (numeric, no MISSING).
if ! [[ "$ref_graphs" =~ ^[0-9]+$ ]] || ! [[ "$cand_graphs" =~ ^[0-9]+$ ]]; then
    echo "FAIL: could not parse graphs-solved from one of the logs"
    fail=1
else
    if [ "$ref_graphs" -lt 1000 ] || [ "$cand_graphs" -lt 1000 ]; then
        echo "FAIL: count < 1000 (reference=$ref_graphs candidate=$cand_graphs)"
        fail=1
    fi
fi

# Condition 2: verify failures = 0 in both.
if [ "$ref_fails" != "0" ] || [ "$cand_fails" != "0" ]; then
    echo "FAIL: verify failures nonzero (reference=$ref_fails candidate=$cand_fails)"
    fail=1
fi

# Condition 3: exact inventory match.
extract "$ref" | sed -n '4,$p' > /tmp/gate_inv_ref.$$
extract "$cand" | sed -n '4,$p' > /tmp/gate_inv_cand.$$
if ! diff -q /tmp/gate_inv_ref.$$ /tmp/gate_inv_cand.$$ >/dev/null; then
    echo "FAIL: cycle inventory mismatch (first differences below)"
    diff /tmp/gate_inv_ref.$$ /tmp/gate_inv_cand.$$ | head -20
    fail=1
else
    total=$(awk '{s+=$1} END {print s+0}' /tmp/gate_inv_ref.$$)
    echo "inventory: identical across $total (nonce,difficulty) instances"
fi
rm -f /tmp/gate_inv_ref.$$ /tmp/gate_inv_cand.$$

# Condition 3 sanity: total vs expected rate (~4.8 per 200 graphs => ~24/1000).
if [ "$fail" = "0" ] && [[ "$ref_cycles" =~ ^[0-9]+$ ]]; then
    expected=$(python3 -c "print($ref_graphs/42.0)")
    # binomial 95% interval around the expectation
    lo=$(python3 -c "import math; n=$ref_graphs; p=1/42; mu=n*p; s=math.sqrt(n*p*(1-p)); print(int(math.floor(mu-1.96*s)))")
    hi=$(python3 -c "import math; n=$ref_graphs; p=1/42; mu=n*p; s=math.sqrt(n*p*(1-p)); print(int(math.ceil(mu+1.96*s)))")
    echo "sanity: cycles=$ref_cycles vs binomial 95% interval [$lo,$hi] at rate 1/42 (expected ~$(python3 -c "print(round($ref_graphs/42.0,1))"))"
    if [ "$ref_cycles" -lt "$lo" ] || [ "$ref_cycles" -gt "$hi" ]; then
        echo "FAIL: reference total $ref_cycles outside binomial 95% interval [$lo,$hi]; the REFERENCE run itself is invalid"
        fail=1
    fi
fi

if [ "$fail" != "0" ]; then
    echo "gate_inventory: FAIL"
    exit 1
fi
echo "gate_inventory: PASS"
