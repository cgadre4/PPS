"""
What the app remembers from one start to the next: a few settings that belong to the user and not to a scene.

Only those that are not what config.json says are kept, each with the value that it replaced. If config.json says something else
at the next start, it has been edited since, and is right.
"""
import json
import math
import os
from collections.abc import Hashable, Mapping
from typing import TYPE_CHECKING, NamedTuple, Protocol

if TYPE_CHECKING:
    from particle_mesh.ui.session import Session

# By key of ui.edits. Those of BY_SCENE come with a scene, too, and then they are not the user's choice
KEYS = ("ui_scale", "palette", "color_by", "fps_cap", "brush_radius", "spawn_density", "tool_strength", "scene_count")
BY_SCENE = "palette", "color_by"
FOLDED = "folded"               # the sections of the settings that are folded, as a list of names
WRITE_AFTER = 2.0               # seconds after the last change
MOST_BYTES = 1 << 16            # no file of ours is larger


class Entry(NamedTuple):
    value: Hashable
    replaces: Hashable          # what it was without this entry


class Sections(Protocol):
    """The card with the settings: ui.kit.panel.Panel."""
    folded: set[str]
    def get(self, key: str) -> object | None: ...
    def toggle(self, section: str) -> None: ...


class UserFile:
    """Keeps entries in a JSON file. Nothing else reads or writes it."""

    def __init__(self, path: str):
        self.path = path

    def load(self) -> tuple[dict[str, Entry], str]:
        """(the entries, what is wrong with the file). A file that is not there is no mistake."""
        try:
            with open(self.path, encoding="utf-8") as file:
                text = file.read(MOST_BYTES + 1)
            return {key: _entry(pair) for key, pair in json.loads(text)["settings"].items()}, ""
        except FileNotFoundError:
            return {}, ""
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
            return {}, f"{type(error).__name__}: {error}"

    def save(self, entries: Mapping[str, Entry]) -> None:
        """Under another name first, so that there is always a whole one. OSError if that does not work."""
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        part = f"{self.path}.{os.getpid()}.part"
        text = json.dumps({"version": 1, "settings": {
            key: {"value": entry.value, "replaces": entry.replaces} for key, entry in entries.items()}}, indent=2)
        try:
            with open(part, "w", encoding="utf-8") as file:
                file.write(text)
            os.replace(part, self.path)
        finally:
            if os.path.exists(part):
                os.remove(part)


def _entry(pair):
    return Entry(*(tuple(value) if isinstance(value, list) else value for value in (pair["value"], pair["replaces"])))


class Memory:
    """Brings the settings back at the start, and keeps the file up to date while the app runs."""

    def __init__(self, file: UserFile, session: "Session", sections: Sections):
        """sections: the settings on the screen, before anybody has folded anything."""
        self._file, self._session = file, session
        usual = session.edits.usual()
        self._usual = {**{key: usual[key] for key in KEYS}, FOLDED: tuple(sorted(sections.folded))}
        self._recall(sections)
        self._scene = session.engine.scene_version
        self._seen = self._now(sections)            # in the last frame
        self._own = dict(self._seen)                # what the user has chosen
        self._written = self._entries()
        self._due = math.inf                        # when to write

    def _recall(self, sections):
        entries, problem = self._file.load()
        edits, wrong = self._session.edits, []
        for key, (value, replaces) in entries.items():
            if key not in self._usual or replaces != self._usual[key]:
                continue                            # of another version, or config.json has been edited
            if key != FOLDED:
                if not edits.apply_if_valid(key, value):
                    wrong.append(edits.name(key))
            elif isinstance(value, tuple) and all(isinstance(section, str) for section in value):
                for section in sections.folded ^ {section for section in value if sections.get(section)}:
                    sections.toggle(section)
            else:
                wrong.append("Folded sections")
        if problem:
            self._session.notices.say(f"The settings of the last time cannot be read, so they are the usual ones. {problem}",
                                      "warning", seconds=8.0)
        elif wrong:
            self._session.notices.say(f"Of the last time these make no sense, and are the usual ones: {', '.join(wrong)}",
                                      "warning", seconds=8.0)

    def _now(self, sections):
        return {**{key: self._session.edits.read(key) for key in KEYS}, FOLDED: tuple(sorted(sections.folded))}

    def _entries(self):
        return {key: Entry(value, self._usual[key]) for key, value in self._own.items() if value != self._usual[key]}

    def update(self, sections: Sections) -> None:
        """Once per frame, at its end."""
        now, scene, clock = self._now(sections), self._session.engine.scene_version, self._session.clock
        if now != self._seen:
            for key, value in now.items():
                if value != self._seen[key] and not (key in BY_SCENE and scene != self._scene):
                    self._own[key] = value
            self._seen, self._due = now, clock() + WRITE_AFTER
        self._scene = scene
        if clock() >= self._due:
            self.write()

    def write(self) -> None:
        """Now, if there is anything new, and by the thread of the session's store: Store.finish() waits for it."""
        self._due, entries = math.inf, self._entries()
        if entries != self._written:
            self._written = entries
            self._session.store.write(lambda: self._file.save(entries))
