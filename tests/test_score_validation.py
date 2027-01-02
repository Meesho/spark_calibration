import unittest

from pyspark.sql import SparkSession

from spark_calibration import Betacal


class ScoreValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("spark-calibration-score-validation")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .config("spark.sql.shuffle.partitions", "1")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def setUp(self):
        self.model = Betacal()
        # A model with fixed coefficients makes the prediction tests deterministic.
        self.model.a, self.model.b, self.model.c = 1.0, 1.0, 0.0

    def test_fit_rejects_all_null_scores_with_value_error(self):
        df = self.spark.createDataFrame(
            [(None, 0), (None, 1)], "score double, label int"
        )
        with self.assertRaisesRegex(ValueError, "All rows contained null values"):
            Betacal().fit(df)

    def test_fit_rejects_empty_training_data(self):
        df = self.spark.createDataFrame([], "score double, label int")
        with self.assertRaisesRegex(ValueError, "Cannot fit model on empty DataFrame"):
            Betacal().fit(df)

    def test_predict_preserves_all_null_scores(self):
        df = self.spark.createDataFrame(
            [(1, None), (2, None)], "id int, raw_score double"
        )
        result = self.model.predict(
            df, score_col="raw_score", prediction_col="calibrated"
        )
        self.assertEqual(result.columns, ["id", "raw_score", "calibrated"])
        self.assertEqual(
            [(row.id, row.calibrated) for row in result.orderBy("id").collect()],
            [(1, None), (2, None)],
        )

    def test_predict_preserves_empty_dataframe(self):
        df = self.spark.createDataFrame([], "score double")
        result = self.model.predict(df)
        self.assertEqual(result.columns, ["score", "prediction"])
        self.assertEqual(result.collect(), [])

    def test_predict_mixed_null_and_valid_scores(self):
        df = self.spark.createDataFrame(
            [(1, None), (2, 0.25), (3, 0.75)], "id int, score double"
        )
        rows = self.model.predict(df).orderBy("id").collect()
        self.assertIsNone(rows[0].prediction)
        self.assertAlmostEqual(rows[1].prediction, 0.25)
        self.assertAlmostEqual(rows[2].prediction, 0.75)

    def test_predict_rejects_out_of_range_even_with_null_scores(self):
        for invalid in (-0.1, 1.1):
            with self.subTest(score=invalid):
                df = self.spark.createDataFrame(
                    [(None,), (0.5,), (invalid,)], "score double"
                )
                with self.assertRaisesRegex(ValueError, "Scores must be in range"):
                    self.model.predict(df)

    def test_fit_with_mixed_valid_scores_and_nulls(self):
        df = self.spark.createDataFrame(
            [(0.2, 0, 1.0), (0.4, 1, 1.0), (0.6, 0, 2.0),
             (0.8, 1, 2.0), (None, 0, 1.0)],
            "score double, label int, weight double",
        )
        model = Betacal().fit(df, weight_col="weight")
        self.assertIsNotNone(model.a)
        self.assertIsNotNone(model.b)
        self.assertIsNotNone(model.c)
        self.assertEqual(model.predict(df).count(), 5)

    def test_fit_rejects_out_of_range_scores(self):
        df = self.spark.createDataFrame(
            [(None, 0), (1.1, 1)], "score double, label int"
        )
        with self.assertRaisesRegex(ValueError, "Scores must be in range"):
            Betacal().fit(df)


if __name__ == "__main__":
    unittest.main()
