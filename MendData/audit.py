"""Audit logging module for MendData."""

from datetime import datetime
from numbers import Integral
from pathlib import Path


class AuditLog:
    """Record and export dataset cleaning activities.

    Args:
        None

    Returns:
        None

    Raises:
        None
    """

    def __init__(self):
        """Create an empty audit log.

        Args:
            None

        Returns:
            None

        Raises:
            None
        """
        self._entries = []

    @property
    def entries(self):
        """Return a copy of the audit records.

        Args:
            None

        Returns:
            list: Copies of all recorded audit entries.

        Raises:
            None
        """
        return [entry.copy() for entry in self._entries]

    def record(self, step, reason, affected=0):
        """Record a dataset cleaning activity.

        Args:
            step (str): Description of the cleaning step.
            reason (str): Reason for performing the step.
            affected (int): Number of affected rows or cells.

        Returns:
            None

        Raises:
            TypeError: If step or reason is not a string, or if affected is not an integer.
            ValueError: If step or reason is empty, or if affected is negative.
        """
        if not isinstance(step, str):
            raise TypeError("Step must be a string.")
        if not step.strip():
            raise ValueError("Step cannot be empty.")
        if not isinstance(reason, str):
            raise TypeError("Reason must be a string.")
        if not reason.strip():
            raise ValueError("Reason cannot be empty.")
        if isinstance(affected, bool) or not isinstance(affected, Integral):
            raise TypeError("Affected must be a non-negative integer.")
        if affected < 0:
            raise ValueError("Affected cannot be negative.")

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._entries.append(
            {
                "timestamp": timestamp,
                "step": step.strip(),
                "reason": reason.strip(),
                "affected": affected,
            }
        )

    def export(self, path=None):
        """Export the audit history as readable text.

        Args:
            path (str or Path, optional): File path where the report will be saved.

        Returns:
            str: The audit history as readable text.

        Raises:
            TypeError: If path is provided and is not a string or Path.
            OSError: If the report cannot be written to the given path.
        """
        if path is not None and not isinstance(path, (str, Path)):
            raise TypeError("Path must be a string, Path, or None.")

        lines = ["MendData Cleaning History"]
        if not self._entries:
            lines.append("No cleaning activities recorded.")
        else:
            for number, entry in enumerate(self._entries, start=1):
                lines.append(
                    f"{number}. {entry['step']}\n"
                    f"   Timestamp: {entry['timestamp']}\n"
                    f"   Reason: {entry['reason']}\n"
                    f"   Affected: {entry['affected']}"
                )

        report = "\n".join(lines)
        if path is not None:
            Path(path).write_text(report + "\n", encoding="utf-8")
        return report

    def __len__(self):
        """Return the number of recorded activities.

        Args:
            None

        Returns:
            int: Number of audit entries.

        Raises:
            None
        """
        return len(self._entries)

    def __repr__(self):
        """Return a readable representation of the audit log.

        Args:
            None

        Returns:
            str: Representation of the AuditLog object.

        Raises:
            None
        """
        return f"AuditLog(entries={len(self._entries)})"
