"""Quality scoring module for MendData."""

from collections.abc import Mapping
from math import isclose, isfinite
from numbers import Real

import numpy as np
import pandas as pd


class QualityScorer:
    """Calculate and compare dataset quality scores.

    Args:
        weights (Mapping, optional): Custom weights for completeness,
            uniqueness, and validity. Defaults to 0.4, 0.3, and 0.3.

    Returns:
        None

    Raises:
        TypeError: If weights is not a mapping.
        ValueError: If weights are invalid or do not sum to 1.
    """

    def __init__(self, weights=None):
        """Initialize the scorer with default or custom weights.

        Args:
            weights (Mapping, optional): Custom scoring weights.

        Returns:
            None

        Raises:
            TypeError: If weights is not a mapping.
            ValueError: If keys, values, or total weight are invalid.
        """
        if weights is None:
            weights = {
                "completeness": 0.40,
                "uniqueness": 0.30,
                "validity": 0.30
            }

        if not isinstance(weights, Mapping):
            raise TypeError("Weights must be a mapping.")

        required = {"completeness", "uniqueness", "validity"}

        if set(weights.keys()) != required:
            raise ValueError(
                "Weights must contain completeness, uniqueness, and validity."
            )

        checked_weights = {}

        for name, value in weights.items():
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
            ):
                raise TypeError("Weights must be real numbers.")

            if not isfinite(float(value)) or value < 0:
                raise ValueError(
                    "Weights must be finite and non-negative."
                )

            checked_weights[name] = float(value)

        if not isclose(
            sum(checked_weights.values()),
            1.0,
            rel_tol=0.0,
            abs_tol=1e-9
        ):
            raise ValueError("Weights must sum to 1.")

        self._weights = checked_weights

    @property
    def weights(self):
        """Return a copy of the scoring weights.

        Args:
            None

        Returns:
            dict: A copy of the scoring weights.

        Raises:
            None
        """
        return self._weights.copy()

    def breakdown(self, data):
        """Calculate completeness, uniqueness, and validity scores.

        Args:
            data (pandas.DataFrame): Dataset to evaluate.

        Returns:
            dict: Three quality scores ranging from 0 to 100.

        Raises:
            TypeError: If data is not a pandas DataFrame.
        """
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Data must be a pandas DataFrame.")

        if data.empty:
            return {
                "completeness": 0.0,
                "uniqueness": 0.0,
                "validity": 0.0,
            }

        completeness = (
            1 - data.isna().sum().sum() / data.size
        ) * 100
        duplicate_count = data.duplicated().sum()
        uniqueness = (
            1 - duplicate_count / len(data)
        ) * 100

        numeric_data = data.select_dtypes(
            include="number", exclude=["bool", "boolean"]
        )
        valid_count = 0
        total_count = 0

        for column in numeric_data.columns:
            values = numeric_data[column].dropna().astype(float)
            if values.empty:
                continue

            total_count += len(values)
            finite_values = values[np.isfinite(values)]
            if finite_values.empty:
                continue

            q1 = finite_values.quantile(0.25)
            q3 = finite_values.quantile(0.75)
            iqr = q3 - q1

            if iqr == 0:
                valid_count += len(finite_values)
                continue

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            valid_count += (
                (finite_values >= lower) & (finite_values <= upper)
            ).sum()

        if total_count == 0:
            validity = 100.0
        else:
            validity = (valid_count / total_count) * 100

        return {
            "completeness": round(float(completeness), 2),
            "uniqueness": round(float(uniqueness), 2),
            "validity": round(float(validity), 2),
        }

    def score(self, data):
        """Calculate the overall weighted quality score.

        Args:
            data (pandas.DataFrame): Dataset to evaluate.

        Returns:
            float: Overall quality score rounded to 1 decimal place.

        Raises:
            TypeError: If data is not a pandas DataFrame.
        """
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Data must be a pandas DataFrame.")

        if data.empty:
            return 0.0

        parts = self.breakdown(data)

        total = sum(
            parts[name] * self._weights[name]
            for name in self._weights
        )

        return round(float(total), 1)

    def compare(self, before, after):
        """Compare dataset quality before and after cleaning.

        Args:
            before (pandas.DataFrame): Original dataset.
            after (pandas.DataFrame): Cleaned dataset.

        Returns:
            dict: Before score, after score, and score change.

        Raises:
            TypeError: If either input is not a DataFrame.
        """
        before_score = self.score(before)
        after_score = self.score(after)
        return {
            "before": before_score,
            "after": after_score,
            "change": round(after_score - before_score, 1) + 0.0,
        }


    def __repr__(self):
        """Return a readable representation of the scorer.

        Args:
            None

        Returns:
            str: Representation of the QualityScorer object.

        Raises:
            None
        """
        return f"QualityScorer(weights={self._weights})"
