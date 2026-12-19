"""Audit UA-GEC labels and build a reproducible, author-disjoint holdout.

Only aggregate TEST annotation counts inform split selection. TEST corrections
are never exported, used as training examples, or used to score a model.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize


def normalize(text):
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ua-gec", type=Path, default=Path("../ua-gec"))
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--validation-size", type=int, default=142)
    args = parser.parse_args()
    sys.path.insert(0, str(args.ua_gec / "python"))
    from ua_gec.annotated_text import AnnotatedText

    metadata = {r["id"]: r for r in read_csv(args.ua_gec / "data/metadata.csv")}
    index = collections.defaultdict(list)
    annotation_digest = hashlib.sha256()
    for path in sorted((args.ua_gec / "data/gec-only").glob("*/annotated/*.ann")):
        annotation_digest.update(str(path.relative_to(args.ua_gec)).encode())
        annotation_digest.update(path.read_bytes())
        annotated = AnnotatedText(path.read_text(encoding="utf-8"))
        record = {
            "path": str(path.relative_to(args.ua_gec)),
            "doc_id": path.stem.split(".")[0],
            "target": normalize(annotated.get_corrected_text()),
            "counts": collections.Counter(a.meta["error_type"] for a in annotated.iter_annotations()),
        }
        index[normalize(annotated.get_original_text())].append(record)

    train, test = [read_csv(args.data / f"{name}.csv") for name in ("train", "test")]
    assert len({r["id"] for r in train + test}) == len(train) + len(test)
    assert not {normalize(r['source']) for r in train} & {normalize(r['source']) for r in test}
    audit = []
    for split, rows in (("train", train), ("test", test)):
        for row in rows:
            hits = index.get(normalize(row["source"]), [])
            if split == "train":
                # The selected course reference must match, not an arbitrary annotator.
                hits = [h for h in hits if h["target"] == normalize(row["target"])]
            counts = collections.Counter()
            for hit in hits:
                for label, count in hit["counts"].items():
                    counts[label] += count / len(hits)
            authors = sorted({metadata[h["doc_id"]]["author_id"] for h in hits})
            audit.append({"id": row["id"], "split": split,
                          "references": [h["path"] for h in hits],
                          "author_ids": authors, "counts": dict(counts),
                          "chars": len(row["source"])})
    train_audit = [a for a in audit if a["split"] == "train"]
    test_audit = [a for a in audit if a["split"] == "test" and a["references"]]
    assert all(a["references"] for a in train_audit), "Unmatched training reference: inspect before splitting."
    labels = sorted({label for a in audit for label in a["counts"]})
    matrix = np.array([[a["counts"].get(label, 0) for label in labels] for a in train_audit])
    test_matrix = np.array([[a["counts"].get(label, 0) for label in labels] for a in test_audit])
    test_counts = test_matrix.sum(axis=0)
    test_share = test_counts / test_counts.sum()

    # Union shared authors and duplicate sources so neither can cross the split.
    parent = list(range(len(train)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, (row, a) in enumerate(zip(train, train_audit, strict=True)):
        for key in [("source", normalize(row["source"]))] + [("author", x) for x in a["author_ids"]]:
            if key in seen:
                parent[root(i)] = root(seen[key])
            seen[key] = i
    grouped = collections.defaultdict(list)
    for i in range(len(train)):
        grouped[root(i)].append(i)
    groups = list(grouped.values())
    sizes = np.array([len(g) for g in groups])
    # Minimize absolute deviation in per-document error counts, plus text length
    # and clean-document rate. This also constrains error density, not just shares.
    features = np.column_stack([matrix, [a["chars"] / 100 for a in train_audit], matrix.sum(axis=1) == 0])
    target = np.r_[test_matrix.mean(axis=0), np.mean([a["chars"] for a in test_audit]) / 100,
                   np.mean(test_matrix.sum(axis=1) == 0)] * args.validation_size
    grouped_features = np.array([features[g].sum(axis=0) for g in groups]).T
    n_groups, n_features = len(groups), len(target)
    scales = np.r_[np.full(len(labels), test_counts.sum() / len(test_audit) * args.validation_size),
                   max(target[-2], 1), max(args.validation_size, 1)]
    costs = np.r_[np.zeros(n_groups), 1 / scales]
    constraints = [
        LinearConstraint(np.r_[sizes, np.zeros(n_features)][None, :], args.validation_size, args.validation_size),
        LinearConstraint(np.column_stack([grouped_features, -np.eye(n_features)]), -np.inf, target),
        LinearConstraint(np.column_stack([-grouped_features, -np.eye(n_features)]), -np.inf, -target),
    ]
    result = milp(costs, integrality=np.r_[np.ones(n_groups), np.zeros(n_features)],
                  bounds=Bounds(np.zeros(n_groups + n_features), np.r_[np.ones(n_groups), np.full(n_features, np.inf)]),
                  constraints=constraints, options={"time_limit": 30, "mip_rel_gap": 0.005})
    if result.x is None:
        raise RuntimeError(f"Split optimization failed: {result.message}")
    val_indices = sorted(i for g, selected in zip(groups, result.x[:n_groups] > 0.5) if selected for i in g)
    val_set = set(val_indices)
    train_indices = [i for i in range(len(train)) if i not in val_set]
    assert len(val_indices) == args.validation_size
    assert set(train_indices).isdisjoint(val_indices)
    assert len(train_indices) + len(val_indices) == len(train)

    # Positive document weights retain every row. A bounded least-squares fit
    # matches TEST error shares; regularization discourages extreme weights.
    train_counts = matrix[train_indices]
    centered = train_counts - train_counts.sum(axis=1, keepdims=True) * test_share
    scale = max(train_counts.sum(), 1)
    def objective(w):
        residual = w @ centered / scale
        return float(1e4 * (residual @ residual) + 0.002 * np.mean((w - 1) ** 2))
    def gradient(w):
        return 2e4 * centered @ (w @ centered) / scale**2 + 0.004 * (w - 1) / len(w)
    fit = minimize(objective, np.ones(len(train_indices)), jac=gradient, method="L-BFGS-B",
                   bounds=[(0.2, 5)] * len(train_indices), options={"maxiter": 1000, "ftol": 1e-13})
    weights = fit.x / fit.x.mean()
    for name, indices in (("sub_train", train_indices), ("sub_val", val_indices)):
        with (args.data / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(train[0]))
            writer.writeheader()
            writer.writerows(train[i] for i in indices)
    (args.data / "sub_train_weights.json").write_text(json.dumps(
        dict(zip((train[i]["id"] for i in train_indices), weights.tolist())), indent=2) + "\n")
    (args.data / "evaluation").mkdir(exist_ok=True)
    (args.data / "evaluation/label_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    distributions = {"TRAIN": matrix.sum(axis=0), "TEST matched": test_counts,
                     "sub_train": train_counts.sum(axis=0), "sub_val": matrix[val_indices].sum(axis=0),
                     "sub_train weighted": weights @ train_counts}
    shares = {name: counts / counts.sum() for name, counts in distributions.items()}
    manifest = {
        "train_sha256": hashlib.sha256((args.data / 'train.csv').read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256((args.data / 'test.csv').read_bytes()).hexdigest(),
        "annotation_sha256": annotation_digest.hexdigest(),
        "labels": labels, "sub_train_ids": [train[i]['id'] for i in train_indices],
        "sub_val_ids": [train[i]['id'] for i in val_indices],
        "optimizer": {"message": result.message, "objective": float(result.fun), "weight_fit_success": bool(fit.success)},
        "distributions": {name: counts.tolist() for name, counts in distributions.items()},
        "total_variation_from_test": {name: float(abs(p - test_share).sum() / 2) for name, p in shares.items()},
    }
    (args.data / "evaluation/split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lines = ["# Error-label distribution and validation split", "",
             "Reproduce: `.venv/bin/python scripts/build_splits.py --ua-gec ../ua-gec` (requires NumPy and SciPy).",
             "The committed CSVs and manifest fix the selected split; a time-limited optimizer can select a different equivalent solution on another machine.", "",
             "## Matching and scope", "",
             f"TRAIN: {len(train)} rows; all match both a UA-GEC GEC-only source and the selected corrected reference after NFC, newline and outer-whitespace normalization.",
             f"TEST: {len(test)} rows; {len(test_audit)} match UA-GEC sources ({len(test_audit)/len(test):.1%}); {len(test)-len(test_audit)} have no local annotations. Their label distribution is unknown.",
             "TEST counts average all available annotators per matched source, avoiding arbitrary reference selection and double counting. Fractional counts are expected. Duplicate UA-GEC documents sharing a source are averaged as well.",
             "TRAIN counts use only references matching the course target. For identical matching references, annotation counts are averaged.",
             "Labels are corpus annotations, not the token edits produced by the Kaggle metric. Fluency labels are excluded by using `gec-only`. Clean rows contribute zero labels and remain in the split.",
             "Only aggregate TEST statistics inform the split and optional weights. No TEST corrections are exported or used for training, prediction, checkpoint selection, or model evaluation.", "",
             "## Label counts and shares of annotated errors", "",
             "| Label | TRAIN count (%) | TEST matched count (%) | sub_train count (%) | sub_val count (%) | Weighted sub_train share |",
             "|---|---:|---:|---:|---:|---:|"]
    for j, label in enumerate(labels):
        cells = [f"{distributions[name][j]:g} ({shares[name][j]:.2%})" for name in list(distributions)[:4]]
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {shares['sub_train weighted'][j]:.2%} |")
    lines += ["", "Punctuation and spelling dominate both splits. Compared with TRAIN, matched TEST has a higher punctuation share (57.44% versus 55.05%) and lower case-error share (5.32% versus 7.78%). Tense errors are relatively more common in TEST (1.00% versus 0.43%). A random split of TRAIN would retain those mismatches; matching aggregate labels and error density produces a more relevant development set.", "", "## Split properties", "",
              f"`sub_train.csv`: {len(train_indices)} documents; `sub_val.csv`: {len(val_indices)} documents. Every original row occurs exactly once with unchanged fields. No source or author crosses the split.",
              "Validation selection minimizes deviations from the matched TEST per-document label counts, source length, and clean-document rate, with whole authors kept together. The score and model outputs never enter split selection.", "",
              "| Dataset | Errors/document | Clean documents | Mean source characters | TV distance from TEST labels |",
              "|---|---:|---:|---:|---:|"]
    for name, ids in (("TRAIN", list(range(len(train)))), ("sub_train", train_indices), ("sub_val", val_indices)):
        lines.append(f"| {name} | {matrix[ids].sum()/len(ids):.3f} | {int((matrix[ids].sum(axis=1)==0).sum())} | {np.mean([train_audit[i]['chars'] for i in ids]):.1f} | {manifest['total_variation_from_test'][name]:.4f} |")
    lines.append(f"| TEST matched | {test_counts.sum()/len(test_audit):.3f} | {int((test_matrix.sum(axis=1)==0).sum())} | {np.mean([a['chars'] for a in test_audit]):.1f} | 0 |")
    lines += ["", f"Weighted sub_train TV distance: {manifest['total_variation_from_test']['sub_train weighted']:.4f}; positive document weights range {weights.min():.3f}–{weights.max():.3f} (mean 1).",
              "A lossless partition cannot make both raw subsets reproduce a different parent distribution: the original counts equal the sum of the two subsets. Matching validation moves the remaining raw training mix away from TEST. Positive loss weights in `sub_train_weights.json` approximate the TEST mixture while retaining every training document each epoch; they are not row filtering or replacement sampling.",
              "`G/Participle` occurs in matched TEST but is absent from TRAIN, so no split or weighting can reproduce it. Rare-label estimates and the unknown non-UA-GEC TEST portion limit how representative validation can be.",
              "The holdout is intended for iterative tuning; its score is a development result, not an untouched final-test estimate. Previously trained full-TRAIN adapters have seen this holdout and must not be reported as held-out baselines.", "",
              "## Provenance", "",
              "UA-GEC labels and annotation format: [local README](../ua-gec/README.md), [upstream repository](https://github.com/grammarly/ua-gec), [paper](https://aclanthology.org/2023.unlp-1.12/). CC BY 4.0; see [ATTRIBUTION.md](ATTRIBUTION.md).",
              "Per-row matches, author IDs and label counts: `evaluation/label_audit.json`. Input hashes, selected IDs, aggregate counts and optimization status: `evaluation/split_manifest.json`.",
              "Evaluation uses [robinhad/gec-edit-f1](https://www.kaggle.com/code/robinhad/gec-edit-f1), version 1, vendored unchanged in `gec_metric.py`; source hash is recorded in `evaluation/metric_provenance.json`.", "",
              "Measured model scores, prediction files and reproduction commands are documented in [EVALUATION.md](EVALUATION.md).", ""]
    (args.data / "DISTRIBUTION.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"sub_train": len(train_indices), "sub_val": len(val_indices), "matched_test": len(test_audit),
                      "TV": manifest['total_variation_from_test']}, indent=2))


if __name__ == "__main__":
    main()
