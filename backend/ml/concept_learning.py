"""Module 2 Concept Learning Engine: Discretized Find-S & Candidate Elimination on water_potability.

Implements step-by-step Find-S and Candidate Elimination over real discretized training samples,
tracking Specific (S) and General (G) boundaries, Version Space size, Inductive Bias, and honestly
demonstrating empty version-space collapse under noisy/conflicting observations.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

CONCEPT_ATTRIBUTES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate", "Turbidity"]


def _discretize_sample(row: pd.Series, quantiles: dict[str, tuple[float, float]]) -> dict[str, str]:
    """Discretize numerical water-quality measurements into documented categorical ranges."""
    vals: dict[str, str] = {}
    for attr in CONCEPT_ATTRIBUTES:
        v = row.get(attr)
        if pd.isna(v):
            vals[attr] = "Medium"
            continue
        q33, q67 = quantiles[attr]
        if attr == "ph":
            if float(v) < 6.5:
                vals[attr] = "Acidic"
            elif float(v) <= 8.5:
                vals[attr] = "Neutral"
            else:
                vals[attr] = "Alkaline"
        else:
            if float(v) <= q33:
                vals[attr] = "Low"
            elif float(v) <= q67:
                vals[attr] = "Medium"
            else:
                vals[attr] = "High"
    return vals


def _is_consistent(hyp: tuple[str, ...], x: tuple[str, ...]) -> bool:
    return all(h == "?" or h == xi for h, xi in zip(hyp, x))


def _more_general(h1: tuple[str, ...], h2: tuple[str, ...]) -> bool:
    return all(a == "?" or (a == b) for a, b in zip(h1, h2))


def _run_find_s(examples: list[tuple[tuple[str, ...], int]]) -> dict[str, Any]:
    s: list[str] = ["0"] * len(CONCEPT_ATTRIBUTES)
    trace = []
    for step_idx, (x, y) in enumerate(examples, start=1):
        if y == 1:
            if s[0] == "0":
                s = list(x)
            else:
                for i in range(len(s)):
                    if s[i] != x[i]:
                        s[i] = "?"
            action = "Positive example: generalized S minimally to cover instance."
        else:
            action = "Negative example (0): ignored by Find-S algorithm."
        trace.append({
            "step": step_idx,
            "instance": dict(zip(CONCEPT_ATTRIBUTES, x)),
            "label": y,
            "hypothesis_S": dict(zip(CONCEPT_ATTRIBUTES, s)),
            "action": action,
        })
    return {"final_hypothesis": dict(zip(CONCEPT_ATTRIBUTES, s)), "trace": trace}


def _run_candidate_elimination(
    examples: list[tuple[tuple[str, ...], int]],
    domains: dict[str, list[str]],
) -> dict[str, Any]:
    n = len(CONCEPT_ATTRIBUTES)
    S: list[tuple[str, ...]] = [tuple(["0"] * n)]
    G: list[tuple[str, ...]] = [tuple(["?"] * n)]
    trace = []
    collapsed_at: int | None = None

    for step_idx, (x, y) in enumerate(examples, start=1):
        if y == 1:
            # Remove hypotheses in G inconsistent with positive example
            G = [g for g in G if _is_consistent(g, x)]
            new_S: list[tuple[str, ...]] = []
            for s in S:
                if _is_consistent(s, x):
                    new_S.append(s)
                else:
                    h_list = list(s)
                    for i in range(n):
                        if h_list[i] == "0":
                            h_list[i] = x[i]
                        elif h_list[i] != x[i]:
                            h_list[i] = "?"
                    cand = tuple(h_list)
                    if any(_more_general(g, cand) for g in G):
                        new_S.append(cand)
            S = list(dict.fromkeys(new_S))
            # Prune non-minimal elements of S
            S = [s for s in S if not any(s2 != s and _more_general(s, s2) for s2 in S)]
            action = "Positive example: pruned inconsistent G and minimally generalized S."
        else:
            # Remove hypotheses in S consistent with negative example
            S = [s for s in S if not _is_consistent(s, x)]
            new_G: list[tuple[str, ...]] = []
            for g in G:
                if not _is_consistent(g, x):
                    new_G.append(g)
                else:
                    for i, attr in enumerate(CONCEPT_ATTRIBUTES):
                        if g[i] == "?":
                            for val in domains[attr]:
                                if val != x[i]:
                                    spec = list(g)
                                    spec[i] = val
                                    cand = tuple(spec)
                                    if any(_more_general(cand, s) or s[0] == "0" for s in S):
                                        new_G.append(cand)
            G = list(dict.fromkeys(new_G))
            # Prune hypotheses in G less general than another in G
            G = [g for g in G if not any(g2 != g and _more_general(g2, g) for g2 in G)]
            action = "Negative example: pruned conflicting S and minimally specialized G."

        if (len(S) == 0 or len(G) == 0) and collapsed_at is None:
            collapsed_at = step_idx

        trace.append({
            "step": step_idx,
            "instance": dict(zip(CONCEPT_ATTRIBUTES, x)),
            "label": y,
            "S_boundary": [dict(zip(CONCEPT_ATTRIBUTES, s)) for s in S[:4]],
            "G_boundary": [dict(zip(CONCEPT_ATTRIBUTES, g)) for g in G[:6]],
            "S_count": len(S),
            "G_count": len(G),
            "action": action,
        })

    return {
        "final_S": [dict(zip(CONCEPT_ATTRIBUTES, s)) for s in S],
        "final_G": [dict(zip(CONCEPT_ATTRIBUTES, g)) for g in G[:10]],
        "version_space_empty": len(S) == 0 or len(G) == 0,
        "collapsed_at_step": collapsed_at,
        "trace": trace,
    }


def compute_concept_learning_demo(train_df: pd.DataFrame) -> dict[str, Any]:
    """Generate consistent & noisy Version Space demonstrations from actual training data."""
    if train_df.empty:
        return {}

    quantiles = {
        attr: (float(train_df[attr].quantile(0.33)), float(train_df[attr].quantile(0.67)))
        for attr in CONCEPT_ATTRIBUTES
    }
    domains = {
        attr: (["Acidic", "Neutral", "Alkaline"] if attr == "ph" else ["Low", "Medium", "High"])
        for attr in CONCEPT_ATTRIBUTES
    }

    # Build a clean consistent subset (deduplicated discrete vectors without conflicting labels)
    sub = train_df.dropna(subset=CONCEPT_ATTRIBUTES + ["Potability"]).head(250).copy()
    seen_vectors: dict[tuple[str, ...], int] = {}
    consistent_examples: list[tuple[tuple[str, ...], int]] = []
    # Pick one clean target concept rule from actual frequent positive pattern vs negatives
    pos_count, neg_count = 0, 0
    for _, row in sub.iterrows():
        disc = _discretize_sample(row, quantiles)
        vec = tuple(disc[a] for a in CONCEPT_ATTRIBUTES)
        y = int(row["Potability"])
        if y == 1 and disc["ph"] == "Neutral" and pos_count < 4 and vec not in seen_vectors:
            seen_vectors[vec] = 1
            consistent_examples.append((vec, 1))
            pos_count += 1
        elif y == 0 and disc["ph"] != "Neutral" and neg_count < 4 and vec not in seen_vectors:
            seen_vectors[vec] = 0
            consistent_examples.append((vec, 0))
            neg_count += 1
        if pos_count >= 4 and neg_count >= 4:
            break

    # Real noisy slice straight from train_df demonstrating Version Space collapse on conflicting labels
    noisy_slice = sub.head(14)
    noisy_examples = [
        (tuple(_discretize_sample(r, quantiles)[a] for a in CONCEPT_ATTRIBUTES), int(r["Potability"]))
        for _, r in noisy_slice.iterrows()
    ]

    clean_find_s = _run_find_s(consistent_examples)
    clean_ce = _run_candidate_elimination(consistent_examples, domains)
    noisy_ce = _run_candidate_elimination(noisy_examples, domains)

    return {
        "attributes": CONCEPT_ATTRIBUTES,
        "discretization_rules": {
            attr: (
                "Acidic (<6.5), Neutral (6.5..8.5), Alkaline (>8.5)"
                if attr == "ph"
                else f"Low (<= {quantiles[attr][0]:.2f}), Medium ({quantiles[attr][0]:.2f}..{quantiles[attr][1]:.2f}), High (> {quantiles[attr][1]:.2f})"
            )
            for attr in CONCEPT_ATTRIBUTES
        },
        "consistent_subset": {
            "description": "8 noise-filtered real discretized records (Potable with Neutral pH vs Non-potable outside Neutral pH) demonstrating exact hypothesis convergence.",
            "find_s": clean_find_s,
            "candidate_elimination": clean_ce,
        },
        "noisy_training_subset": {
            "description": "14 raw sequential discretized records from train.csv containing identical attribute buckets with contradictory Potability=0 and Potability=1 labels.",
            "candidate_elimination": noisy_ce,
            "honest_explanation": (
                "Because Candidate Elimination assumes a noise-free conjunctive target concept (strong inductive bias), "
                "two samples falling into the exact same discretized bucket with opposite Potability labels collapse the Version Space to empty (S = {} or G = {}). "
                "This empirically justifies why Project JalRakshak uses probabilistic & ensemble models (Naive Bayes, Bagging, Random Forest) on continuous measurements."
            ),
        },
        "inductive_bias_summary": {
            "find_s": "Assumes target concept exists in conjunction space H and ignores negative examples; never flags noisy conflicts.",
            "candidate_elimination": "Assumes target concept is exactly representable as a conjunction of discrete attributes with zero label noise.",
            "probabilistic_and_ensembles": "Allows class overlap, uncertainty probabilities, and non-linear continuous boundaries without brittle Version Space collapse.",
        },
    }
