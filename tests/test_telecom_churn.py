"""Unit tests verifying raw CSV joins, cleaning, metrics math, and notebook compatibility."""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

from telecom_churn import (
    build_arg_parser,
    compute_classification_metrics,
    find_optimal_cutoff,
    map_binary_flag,
    merge_raw_telecom_tables,
    parse_total_charges,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TelecomChurnTests(unittest.TestCase):
    def test_parse_total_charges_and_binary_flags(self) -> None:
        self.assertEqual(parse_total_charges("1889.5"), 1889.5)
        self.assertIsNone(parse_total_charges("   "))
        self.assertIsNone(parse_total_charges(""))
        self.assertIsNone(parse_total_charges(None))

        self.assertEqual(map_binary_flag("Yes"), 1)
        self.assertEqual(map_binary_flag(" no "), 0)
        with self.assertRaises(ValueError):
            map_binary_flag("Maybe")

    def test_real_csv_dataset_merge_and_cleaning(self) -> None:
        all_rows = merge_raw_telecom_tables(REPO_ROOT, drop_missing_total_charges=False)
        clean_rows = merge_raw_telecom_tables(REPO_ROOT, drop_missing_total_charges=True)

        self.assertEqual(len(all_rows), 7043)
        self.assertEqual(len(clean_rows), 7032)
        churned = sum(row["Churn"] for row in clean_rows)
        non_churned = len(clean_rows) - churned
        self.assertEqual(churned, 1869)
        self.assertEqual(non_churned, 5163)

    def test_classification_metrics_fnr_formula(self) -> None:
        # TP=2, TN=4, FP=1, FN=3 -> Recall=2/5=0.4, FNR=3/5=0.6 (not 3/(4+3)=0.4286)
        y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
        y_prob = [0.9, 0.8, 0.2, 0.1, 0.1, 0.7, 0.1, 0.2, 0.3, 0.4]
        metrics = compute_classification_metrics(y_true, y_prob, cutoff=0.5)

        self.assertEqual((metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"]), (2, 4, 1, 3))
        self.assertAlmostEqual(float(metrics["recall"]), 0.4)
        self.assertAlmostEqual(float(metrics["fnr"]), 0.6)
        self.assertAlmostEqual(float(metrics["specificity"]), 0.8)
        self.assertAlmostEqual(float(metrics["precision"]), 2 / 3)

    def test_find_optimal_cutoff(self) -> None:
        y_true = [0, 0, 0, 1, 1, 1]
        y_prob = [0.1, 0.2, 0.25, 0.35, 0.7, 0.9]
        best = find_optimal_cutoff(y_true, y_prob)
        self.assertEqual(best["cutoff"], 0.3)
        self.assertAlmostEqual(float(best["sensitivity"]), 1.0)
        self.assertAlmostEqual(float(best["specificity"]), 1.0)

    def test_cli_parser_and_notebook_pandas2_compatibility(self) -> None:
        args = build_arg_parser().parse_args(["--n-features", "12", "--cutoff", "0.35"])
        self.assertEqual(args.n_features, 12)
        self.assertAlmostEqual(args.cutoff, 0.35)

        nb_path = REPO_ROOT / "Logistic+Regression+-+Telecom+Churn+Case+Study.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)

        code_cells = [
            "".join(cell.get("source", []))
            for cell in nb["cells"]
            if cell.get("cell_type") == "code"
        ]
        for cell_code in code_cells:
            # Strip IPython line magics before ast.parse
            cleaned = "\n".join(
                line for line in cell_code.splitlines() if not line.lstrip().startswith("%")
            )
            ast.parse(cleaned)

        joined_code = "\n".join(code_cells)
        self.assertNotIn(", 1)", joined_code)
        self.assertNotIn(",1)", joined_code)
        self.assertNotIn("FN/ float(TN+FN)", joined_code)
        self.assertNotIn("FN / float(TN + FN)", joined_code)
        self.assertIn("dtype=int", joined_code)
        self.assertIn("numeric_only=True", joined_code)


if __name__ == "__main__":
    unittest.main()
