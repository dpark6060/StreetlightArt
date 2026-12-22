"""Undo for a config: the newest few changes, each one press-to-release edit.

A change is every edit from the frame a control first changes the config to the
first frame no control is held, so one slider drag (however many frames it
takes) or one checkbox click is one change. Each change keeps a copy of the
whole config from just before it; a config copy takes about half a millisecond
and is made once per change, not per frame.
"""

import collections
import copy
import dataclasses

from ...config.schema import SceneConfig


@dataclasses.dataclass(frozen=True)
class Change:
    """One finished change.

    Attributes:
        before: Copy of the whole config just before the change.
        works: Work tag of every edit in the change.
    """

    before: SceneConfig
    works: frozenset[str]


class EditHistory:
    """The newest changes to a config, undone newest first."""

    def __init__(self, config: SceneConfig, limit: int) -> None:
        """Start with nothing to undo.

        Args:
            config: The working config; undo restores it in place.
            limit: Changes kept; the oldest is dropped past this.
        """
        self._config = config
        self._before = copy.deepcopy(config)  # the config as of the last finished change
        self._works: set[str] = set()  # work tags of the change in progress
        self._changes: collections.deque[Change] = collections.deque(maxlen=limit)

    def __len__(self) -> int:
        """Number of changes that can be undone."""
        return len(self._changes)

    def record(self, works: list[str], editing: bool) -> None:
        """Add one frame's edits, finishing the change once nothing is held.

        Args:
            works: Work tag of each edit made this frame.
            editing: True while a control is still held (a slider mid-drag).
        """
        self._works.update(works)
        if editing or not self._works:
            return
        self._changes.append(Change(self._before, frozenset(self._works)))
        self._before = copy.deepcopy(self._config)
        self._works = set()

    def undo(self) -> list[str]:
        """Put the config back as it was before the newest change.

        Returns:
            The change's work tags, so the caller can redo the work it caused.

        Raises:
            IndexError: There is no change to undo.
        """
        change = self._changes.pop()
        restored = copy.deepcopy(change.before)
        # Set fields on the working object rather than replacing it: the app, the
        # renderer and the scene all hold this config.
        for field in dataclasses.fields(restored):
            setattr(self._config, field.name, getattr(restored, field.name))
        self._before = change.before
        return sorted(change.works)
