"""A native "Save config as" dialog that leaves the frame loop running.

The dialog runs in its own process (portable-file-dialogs, bundled with
imgui-bundle). The app polls it once per frame instead of waiting on it, so
the window keeps drawing while the dialog is up.
"""

from pathlib import Path

from imgui_bundle import portable_file_dialogs as pfd

_TITLE: str = "Save config as"
_TOML_FILTER: list[str] = ["TOML config", "*.toml"]


class SaveConfigDialog:
    """At most one native save dialog for a config file, polled each frame."""

    def __init__(self) -> None:
        """Start with no dialog showing."""
        self._dialog: pfd.save_file | None = None

    @property
    def is_open(self) -> bool:
        """True while the dialog is showing."""
        return self._dialog is not None

    def open(self, start_path: Path) -> None:
        """Show the dialog with start_path's folder and name filled in."""
        self._dialog = pfd.save_file(_TITLE, str(start_path), _TOML_FILTER)

    def poll(self) -> Path | None:
        """Check the dialog without waiting.

        Returns:
            The chosen path on the frame the dialog closes with one; None
            while it is showing, after Cancel, or when none was opened.
        """
        if self._dialog is None or not self._dialog.ready(0):
            return None
        chosen = self._dialog.result()
        self._dialog = None
        if not chosen:
            return None
        return Path(chosen)
