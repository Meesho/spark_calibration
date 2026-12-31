"""Unit tests for metric reporting, independent of a running Spark session."""

from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import MagicMock, Mock, patch


def load_metrics():
    # Only Spark's expressions and aggregates are mocked; execute the actual
    # reporting function, including all Python percentage calculations.
    spark_modules = {
        name: types.ModuleType(name)
        for name in (
            "pyspark",
            "pyspark.ml",
            "pyspark.ml.evaluation",
            "pyspark.sql",
            "pyspark.sql.functions",
            "pyspark.sql.dataframe",
        )
    }
    evaluator = Mock()
    spark_modules["pyspark.ml.evaluation"].BinaryClassificationEvaluator = evaluator
    functions = spark_modules["pyspark.sql.functions"]
    functions.avg = MagicMock()
    functions.pow = MagicMock()
    functions.col = MagicMock()
    functions.log = MagicMock()
    spark_modules["pyspark.sql.dataframe"].DataFrame = MagicMock
    path = Path(__file__).resolve().parents[1] / "src/spark_calibration/metrics.py"
    spec = importlib.util.spec_from_file_location("metrics_under_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, spark_modules):
        spec.loader.exec_module(module)
    return module, evaluator


class MetricsReportingTests(unittest.TestCase):
    def report(self, baselines, calibrated):
        metrics, evaluator = load_metrics()
        brier, log_loss, aucpr, roc_auc = baselines
        cal_brier, cal_log_loss, cal_aucpr, cal_roc_auc = calibrated
        df = MagicMock()
        df.columns = ["score", "label", "prediction"]
        df.select.return_value.collect.side_effect = [
            [(brier,)],
            [(log_loss,)],
            [(cal_brier,)],
            [(cal_log_loss,)],
        ]
        evaluator.side_effect = [
            Mock(**{"evaluate.return_value": value})
            for value in (aucpr, roc_auc, cal_aucpr, cal_roc_auc)
        ]
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            metrics.display_classification_calib_metrics(df)
        self.assertEqual(df.select.call_count, 4)
        self.assertEqual(evaluator.call_count, 4)
        return stdout.getvalue().splitlines()

    def test_zero_brier_baseline_does_not_interrupt_report(self):
        lines = self.report((0.0, 0.4, 0.5, 0.8), (0.1, 0.2, 0.5, 0.9))
        self.assertIn("model brier score loss: 0.0", lines)
        self.assertIn("calibrated model brier score loss: 0.1", lines)
        self.assertEqual(
            [line for line in lines if line.startswith("delta:")],
            ["delta: N/A", "delta: -50.0%", "delta: 0.0%", "delta: 12.5%"],
        )

    def test_zero_baseline_for_each_metric(self):
        for index in range(4):
            with self.subTest(metric=index):
                baselines = [0.4, 0.4, 0.4, 0.4]
                baselines[index] = 0.0
                lines = self.report(baselines, [0.2] * 4)
                expected = ["delta: -50.0%"] * 4
                expected[index] = "delta: N/A"
                self.assertEqual(
                    [line for line in lines if line.startswith("delta:")], expected
                )

    def test_zero_to_zero_is_undefined(self):
        lines = self.report([0.0] * 4, [0.0] * 4)
        self.assertEqual(
            [line for line in lines if line.startswith("delta:")],
            ["delta: N/A"] * 4,
        )

    def test_nonzero_baseline_preserves_delta_format(self):
        lines = self.report((0.4, 0.4, 0.5, 0.8), (0.2, 0.0, 0.5, 0.9))
        self.assertEqual(
            [line for line in lines if line.startswith("delta:")],
            ["delta: -50.0%", "delta: -100.0%", "delta: 0.0%", "delta: 12.5%"],
        )


if __name__ == "__main__":
    unittest.main()
