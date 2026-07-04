"""Export commitment BQM to sparse Q matrix."""

from __future__ import annotations

import json
from pathlib import Path

import scipy.sparse as sp
from dimod import BinaryQuadraticModel


def bqm_to_q_matrix(bqm: BinaryQuadraticModel) -> tuple[sp.csr_matrix, list[str]]:
    var_labels = sorted(str(v) for v in bqm.variables)
    idx = {label: i for i, label in enumerate(var_labels)}
    q = sp.dok_matrix((len(var_labels), len(var_labels)), dtype=float)

    for var, bias in bqm.linear.items():
        i = idx[str(var)]
        q[i, i] = q.get((i, i), 0.0) + float(bias)

    for (u, v), bias in bqm.quadratic.items():
        i, j = idx[str(u)], idx[str(v)]
        if i <= j:
            q[i, j] = q.get((i, j), 0.0) + float(bias)
        else:
            q[j, i] = q.get((j, i), 0.0) + float(bias)

    return q.tocsr(), var_labels


def save_q_matrix(Q: sp.csr_matrix, var_labels: list[str], output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(output_dir / "Q.npz", Q)
    (output_dir / "var_labels.json").write_text(
        json.dumps(var_labels, indent=2), encoding="utf-8"
    )
    n = int(Q.shape[0])
    nnz = int(Q.nnz)
    meta = {
        "n_variables": n,
        "nnz": nnz,
        "density": float(nnz) / float(max(1, n * n)),
        "shape": [n, n],
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
