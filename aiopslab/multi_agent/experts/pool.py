"""Load expert roles grouped by a classification method."""

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ExpertRole:
    id: str
    description: str


@dataclass(frozen=True)
class ExpertPool:
    classification: str
    roles: tuple[ExpertRole, ...]

    def __post_init__(self):
        if not self.classification or not self.roles:
            raise ValueError("Classification and roles must not be empty")
        ids = [role.id for role in self.roles]
        if len(ids) != len(set(ids)):
            raise ValueError("Expert role IDs must be unique")

    def get_role(self, role_id: str) -> ExpertRole:
        for role in self.roles:
            if role.id == role_id:
                return role
        raise KeyError(role_id)


def load_expert_pool(path: str | Path | None = None) -> ExpertPool:
    source = Path(path) if path is not None else files(__package__).joinpath("catalogs/default.yaml")
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    data["roles"] = tuple(ExpertRole(**role) for role in data["roles"])
    return ExpertPool(**data)
