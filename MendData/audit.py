"""Audit logging module for MendData."""

from pathlib import Path


class AuditLog:
    """Record and export dataset cleaning activities."""

    def __init__(self):
        """Create an empty audit log."""
        self._entries = []

    @property
    def entries(self):
        """Return a copy of the audit records."""
        return [entry.copy() for entry in self._entries]

    def record(self, step, reason, affected=0):
        """
        Record a cleaning activity.

        Args:
            step: Description of the cleaning step.
            reason: Reason for performing the step.
            affected: Number of affected rows or cells.
        """
        if not isinstance(step, str):
            raise TypeError("Step must be a string.")

        if not isinstance(reason, str):
            raise TypeError("Reason must be a string.")

        if isinstance(affected, bool) or not isinstance(affected, int):
            raise TypeError("Affected must be an integer.")

        if affected < 0:
            raise ValueError("Affected cannot be negative.")

        self._entries.append({
            "step": step,
            "reason": reason,
            "affected": affected
        })

    def export(self, path=None):
        """
        Export the audit history as readable text.

        Args:
            path: Optional file path where the report will be saved.

        Returns:
            The audit history as a string.
        """
        lines = ["MendData Cleaning History"]

        if not self._entries:
            lines.append("No cleaning activities recorded.")
        else:
            for number, entry in enumerate(self._entries, start=1):
                lines.append(
                    f"{number}. {entry['step']}\n"
                    f"   Reason: {entry['reason']}\n"
                    f"   Affected: {entry['affected']}"
                )

        report = "\n".join(lines)

        if path is not None:
            Path(path).write_text(report + "\n", encoding="utf-8")

        return report

    def __len__(self):
        """Return the number of recorded activities."""
        return len(self._entries)

    def __repr__(self):
        """Return a short representation of the audit log."""
        return f"AuditLog(entries={len(self._entries)})"
        
