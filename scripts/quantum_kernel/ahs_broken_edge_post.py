#!/usr/bin/env python3
"""Greedy broken-edge post-processor for AHS 2-row folding conflicts.

Resolves conflicts caused by edges that were broken during 2-row folding of a
neutral-atom array.  After MWIS selection on the folded graph, certain adjacent
Rydberg-blockaded pairs may both land in the selected set — these are "broken
edges" that violate the independent-set constraint and must be removed.

This module implements an Ebadi-style (2022, Supplementary §Vertex Reduction)
greedy removal: while any broken-edge pair has both endpoints selected, remove
the endpoint with *lower* weight.  Only removal is allowed — no new nodes are
added.

The enhanced ``postprocess_ahs_sample()`` function extends the canonical
Ebadi-style removal with two additional phases drawn from the LP-Quts
weighted-MWIS post-processing methodology (arXiv:2603.28933):

  Phase 1 — Conflict resolution (Ebadi-style, unchanged).
  Phase 2 — Full independent-set enforcement against ALL King-graph edges.
  Phase 3 — Negative-weight pruning: remove any selected node with weight ≤ 0
            that has no remaining conflicts (such nodes only drag the objective
            down).
  Phase 4 — Maximality / greedy augmentation: add back any non-selected,
            non-conflicting node with positive weight, processed in descending
            weight order, repeating until no more can be added without creating
            a conflict against the FULL King-graph edge set.

References
----------
- Ebadi et al., "Quantum optimization of maximum independent set using
  Rydberg atom arrays", Science 376, 1209–1215 (2022).
- LP-Quts (arXiv:2603.28933) — weighted post-processing described as "removing
  the low-weight conflicting vertices and greedily add the highest-weight free
  vertices".
- ``bak/king_graph/ahs_mwis_results/reduce_violations.py`` — earlier Ebadi-style
  violation reduction on bitstrings.
"""

from __future__ import annotations


def postprocess_broken_edges(
    selected_ids: set[str],
    broken_edges: list[tuple[str, str]],
    weights: dict[str, float],
) -> set[str]:
    """Resolve broken-edge conflicts via greedy weight-based removal.

    Iterates over *broken_edges*; for every pair (i, j) where both endpoints
    are still in the selected set, the node with the lower weight is removed.
    After each removal the scan restarts, guaranteeing that the returned set
    contains zero broken-edge conflicts.

    Parameters
    ----------
    selected_ids : set[str]
        Set of node/move IDs selected by the MWIS solver on the folded graph.
        This set is *not* mutated — a new set is returned.
    broken_edges : list[tuple[str, str]]
        List of undirected edge pairs that were broken during 2-row folding.
        Each element is (node_a, node_b).
    weights : dict[str, float]
        Weight for each node.  Nodes not present are treated as weight 0.0.
        The dictionary is *not* mutated.

    Returns
    -------
    set[str]
        Cleaned subset of *selected_ids* with no broken-edge conflicts.

    Complexity
    ----------
    Worst-case O(N\u00b2) in the number of selected nodes when nearly every
    edge is a conflict and each removal triggers a full rescan.  Typical case
    O(N) when few conflicts exist — each removal eliminates all edges incident
    to the removed node, and the algorithm terminates after at most
    ``len(broken_edges)`` removal rounds.

    Examples
    --------
    >>> ids = {"a", "b", "c"}
    >>> edges = [("a", "b")]
    >>> w = {"a": 10.0, "b": 5.0, "c": 3.0}
    >>> sorted(postprocess_broken_edges(ids, edges, w))
    ['a', 'c']
    """
    # Work on a copy to avoid mutating the caller's set.
    result: set[str] = set(selected_ids)

    while True:
        conflict_found = False
        for i, j in broken_edges:
            if i in result and j in result:
                conflict_found = True
                # Lower-weight node is sacrificed; ties break by removing
                # the *first* node (i) for determinism.
                if weights.get(i, 0.0) <= weights.get(j, 0.0):
                    result.discard(i)
                else:
                    result.discard(j)
                # Restart scan — this removal may have resolved other
                # unresolved conflicts that we haven't checked yet.
                break
        if not conflict_found:
            break

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Internal helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _enforce_independent_set(
    selected: set[str],
    conflicts: set[tuple[str, str]],
    weights: dict[str, float],
) -> set[str]:
    """Greedy removal of conflicting nodes to restore independent-set validity.

    Unlike ``postprocess_broken_edges`` which only checks a specific subset
    of edges, this function enforces the independent-set constraint against
    the full edge set (e.g. all King-graph edges, not just broken ones).
    """
    result = set(selected)
    changed = True
    while changed:
        changed = False
        for i, j in conflicts:
            if i in result and j in result:
                if weights.get(i, 0.0) <= weights.get(j, 0.0):
                    result.discard(i)
                else:
                    result.discard(j)
                changed = True
                break
    return result


def _drop_negative_weights(
    selected: set[str],
    weights: dict[str, float],
) -> set[str]:
    """Remove any selected node with weight ≤ 0.

    After full independent-set enforcement, there are no remaining conflicts
    involving these nodes — they are simply dragging the objective down with
    no justification for staying selected.
    """
    return {mid for mid in selected if weights.get(mid, 0.0) > 0.0}


def _greedy_positive_augmentation(
    selected: set[str],
    all_nodes: set[str],
    all_edges: set[tuple[str, str]],
    weights: dict[str, float],
) -> set[str]:
    """Greedily add non-selected, non-conflicting nodes with positive weight.

    Processes nodes in descending weight order.  For each candidate node:
    if it has positive weight AND does not conflict with any node currently
    in the selected set (against the FULL King-graph edge set), it is added.
    The process repeats until no more nodes can be added.

    This is a maximality step: the result is a maximal independent set w.r.t.
    the full edge set (no node can be added without creating a conflict).
    """
    # Build a conflict adjacency lookup for fast checking
    conflicts_with: dict[str, set[str]] = {}
    for n in all_nodes:
        conflicts_with[n] = set()
    for i, j in all_edges:
        conflicts_with.setdefault(i, set()).add(j)
        conflicts_with.setdefault(j, set()).add(i)

    result = set(selected)

    # Sort all non-selected nodes by descending weight
    candidates = sorted(
        (n for n in all_nodes if n not in result),
        key=lambda n: weights.get(n, 0.0),
        reverse=True,
    )

    changed = True
    while changed:
        changed = False
        for node in candidates:
            if node in result:
                continue
            w = weights.get(node, 0.0)
            if w <= 0.0:
                continue
            # Check conflicts against current selected set
            if conflicts_with.get(node, set()) & result:
                continue
            # No conflicts — add it
            result.add(node)
            changed = True
        # After a full pass, restart if we added anything
        # (some nodes might become addable after others are added... wait,
        # actually adding nodes can only INCREASE conflicts, not decrease.
        # So one pass is sufficient. But we restart anyway for safety.)
        if changed:
            break  # One pass is sufficient — adding nodes only adds conflicts

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Enhanced post-processing (LP-Quts two-phase structure)
# ═══════════════════════════════════════════════════════════════════════════════


def postprocess_ahs_sample(
    selected_ids: set[str],
    broken_edges: list[tuple[str, str]],
    all_edges: set[tuple[str, str]],
    weights: dict[str, float],
    *,
    candidate_nodes: set[str] | None = None,
) -> set[str]:
    """Full AHS post-processing pipeline: conflict resolution → negative-weight
    pruning → greedy augmentation.

    This is the enhanced post-processing function that should be used in the
    AHS→dispatch pipeline.  It replaces the two-step pattern of calling
    ``postprocess_broken_edges()`` followed by a separate ``_enforce_independent_set()``
    with a single, complete pipeline that also performs negative-weight cleanup
    and maximality augmentation.

    Phases
    ------
    1. **Broken-edge conflict resolution** (Ebadi-style, unchanged):
       Calls ``postprocess_broken_edges()`` to resolve conflicts caused by
       edges that were broken during 2-row folding.

    2. **Full independent-set enforcement**:
       Enforces the independent-set constraint against ALL King-graph edges
       (not just the broken ones), removing the lower-weight node from each
       conflicting pair.

    3. **Negative-weight pruning** (LP-Quts Phase 2a):
       After all conflicts are resolved, removes any selected node with
       weight ≤ 0.  Such nodes cannot be participating in any remaining
       conflict (there are none), and they only drag the objective down.

    4. **Maximality / greedy augmentation** (LP-Quts Phase 2b):
       If ``candidate_nodes`` is provided, scans all non-selected nodes in
       descending weight order and adds any node with positive weight that
       does not conflict with the current selected set (against the FULL
       all_edges set).  The result is a maximal independent set — no node
       can be added without creating a conflict.

    Parameters
    ----------
    selected_ids : set[str]
        Set of node/move IDs selected by the AHS MWIS solver (raw bitstring).
    broken_edges : list[tuple[str, str]]
        List of edges that were broken during 2-row folding of the layout.
    all_edges : set[tuple[str, str]]
        ALL King-graph conflict edges (Chebyshev ≤ 1) for the full move set.
        Used for Phase 2 (full IS enforcement) and Phase 4 (augmentation).
    weights : dict[str, float]
        Weight for each node.  Nodes not present are treated as weight 0.0.
    candidate_nodes : set[str] | None
        Set of all node IDs available for augmentation.  If ``None``, Phase 4
        (greedy augmentation) is skipped.  Typically this should be the set of
        all layout move IDs in the graph.

    Returns
    -------
    set[str]
        Post-processed independent set with no broken-edge conflicts, no
        King-graph conflicts, no negative-weight nodes, and (if candidate_nodes
        was provided) maximal w.r.t. the full edge set.

    Examples
    --------
    >>> selected = {"a", "b", "c", "neg"}
    >>> broken = [("a", "b")]
    >>> all_edges = {("a", "b"), ("a", "c"), ("b", "c")}
    >>> w = {"a": 10.0, "b": 5.0, "c": 3.0, "neg": -1.0, "addable": 8.0}
    >>> result = postprocess_ahs_sample(
    ...     selected, broken, all_edges, w,
    ...     candidate_nodes={"a", "b", "c", "neg", "addable"},
    ... )
    >>> sorted(result)
    ['a', 'addable']
    """
    # Phase 1: Broken-edge conflict resolution (Ebadi-style, unchanged)
    result = postprocess_broken_edges(selected_ids, broken_edges, weights)

    # Phase 2: Full independent-set enforcement (ALL King-graph edges)
    result = _enforce_independent_set(result, all_edges, weights)

    # Phase 3: Negative-weight pruning
    result = _drop_negative_weights(result, weights)

    # Phase 4: Maximality / greedy augmentation
    if candidate_nodes is not None:
        result = _greedy_positive_augmentation(result, candidate_nodes, all_edges, weights)

    return result
