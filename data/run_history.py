"""Completion and assist history shared across a game and its saves."""

from dataclasses import dataclass, field

from . import constants as c


@dataclass
class RunHistory:
    cleared_levels: list[str] = field(default_factory=list)
    ai_used: bool | None = False
    cheats_used: bool | None = False
    warped: bool = False

    def clear(self, level):
        if level not in self.cleared_levels:
            self.cleared_levels.append(level)

    @property
    def title(self):
        if self.cleared_levels == [c.LEVEL1, c.LEVEL2] and not self.warped:
            return "两关通关"
        return "关卡通关"

    @classmethod
    def from_save(cls, record):
        if record is None:
            return cls(ai_used=None, cheats_used=None)
        cleared = record["cleared_levels"]
        if (not isinstance(cleared, list) or len(cleared) > 2
                or any(level not in c.WORLD_LABELS for level in cleared)
                or len(set(cleared)) != len(cleared)):
            raise ValueError("Invalid cleared levels")
        ai, cheats, warped = record["ai_used"], record["cheats_used"], record["warped"]
        if ((ai is not None and type(ai) is not bool)
                or (cheats is not None and type(cheats) is not bool) or type(warped) is not bool):
            raise ValueError("Invalid assist history")
        return cls(list(cleared), ai, cheats, warped)
