"""Quality scoring module for MendData."""

import pandas as pd


class QualityScorer:
    """Calculate and compare dataset quality scores."""

    def __init__(self, weights=None):
        """Initialize the scorer with default or custom weights."""
        if weights is None:
            weights = {
                "completeness": 0.40,
                "uniqueness": 0.30,
                "validity": 0.30
            }

        required = {"completeness", "uniqueness", "validity"}

        if not isinstance(weights, dict) or set(weights) != required:
            raise ValueError("Weights must contain completeness, uniqueness, and validity.")

        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or value < 0
            for value in weights.values()
        ):
            raise ValueError("Weights must be non-negative numbers.")

        if sum(weights.values()) <= 0:
            raise ValueError("The total weight must be greater than zero.")

        total = sum(weights.values())
        self._weights = {
            name: value / total
            for name, value in weights.items()
        }

    @property
    def weights(self):
        """Return a copy of the scoring weights."""
        return self._weights.copy()

    def breakdown(self, data):
        """
        Calculate the three quality components.

        Returns:
            Dictionary containing completeness, uniqueness, and validity.
        """
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Data must be a pandas DataFrame.")

        if data.size == 0:
            completeness = 100.0
        else:
            completeness = (
                data.notna().sum().sum() / data.size
            ) * 100

        if len(data) == 0:
            uniqueness = 100.0
        else:
            uniqueness = (
                len(data.drop_duplicates()) / len(data)
            ) * 100

        numeric_data = data.select_dtypes(include="number")
        valid_count = 0
        total_count = 0

        for column in numeric_data.columns:
            values = numeric_data[column].dropna()

            if values.empty:
                continue

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            valid_count += ((values >= lower) & (values <= upper)).sum()
            total_count += len(values)

        if total_count == 0:
            validity = 100.0
        else:
            validity = (valid_count / total_count) * 100

        return {
            "completeness": round(float(completeness), 2),
            "uniqueness": round(float(uniqueness), 2),
            "validity": round(float(validity), 2)
        }

    def score(self, data):
        """Calculate the overall quality score from 0 to 100."""
        parts = self.breakdown(data)

        total = sum(
            parts[name] * self._weights[name]
            for name in self._weights
        )

        return round(float(total), 2)

    def compare(self, before, after):
        """
        Compare dataset quality before and after cleaning.

        Returns:
            Dictionary with before, after, and change scores.
        """
        before_score = self.score(before)
        after_score = self.score(after)

        return {
            "before": before_score,
            "after": after_score,
            "change": round(after_score - before_score, 2)
        }

    def __repr__(self):
        """Return a readable representation of the scorer."""
        return f"QualityScorer(weights={self._weights})"
        
