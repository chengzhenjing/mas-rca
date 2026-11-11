"""Team composition management for multi-round diagnosis."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable

from .pool import ExpertPool, ExpertRole, load_expert_pool


@dataclass
class TeamConfig:
    """Immutable snapshot of the expert roles active in one round.

    Build with TeamConfig.default() or TeamConfig.from_roles(...), then
    use add / remove / replace to derive the next round's team without
    mutating the current one.
    """
    roles: tuple[ExpertRole, ...]

    def __post_init__(self):
        ids = [r.id for r in self.roles]
        if len(ids) != len(set(ids)):
            raise ValueError('TeamConfig contains duplicate role IDs')

    # ------------------------------------------------------------------ #
    # Factory methods                                                       #
    # ------------------------------------------------------------------ #

    @classmethod
    def default(cls, pool: ExpertPool | None = None) -> TeamConfig:
        """All roles of the given pool (default: the YAML catalog)."""
        return cls(roles=tuple(r for r in (pool or load_expert_pool()).roles if r.kind == 'domain'))

    @classmethod
    def from_roles(cls, roles: Iterable[ExpertRole]) -> TeamConfig:
        return cls(roles=tuple(roles))

    # ------------------------------------------------------------------ #
    # Non-mutating adjustment helpers                                       #
    # ------------------------------------------------------------------ #

    def add(self, *roles: ExpertRole) -> TeamConfig:
        """Return a new TeamConfig with the given roles appended."""
        existing_ids = {r.id for r in self.roles}
        for role in roles:
            if role.id in existing_ids:
                raise ValueError(f"Role '{role.id}' is already in the team")
            existing_ids.add(role.id)
        return TeamConfig(roles=(*self.roles, *roles))

    def remove(self, *role_ids: str) -> TeamConfig:
        """Return a new TeamConfig with the given role IDs removed."""
        missing = set(role_ids) - {r.id for r in self.roles}
        if missing:
            raise ValueError(f"Role IDs not in team: {missing}")
        return TeamConfig(roles=tuple(r for r in self.roles if r.id not in role_ids))

    def replace(self, role_id: str, new_role: ExpertRole) -> TeamConfig:
        """Swap one role for another (e.g. specialise an existing slot)."""
        if not any(r.id == role_id for r in self.roles):
            raise ValueError(f"Role '{role_id}' not found in team")
        if new_role.id != role_id and any(r.id == new_role.id for r in self.roles):
            raise ValueError(f"Role '{new_role.id}' already exists in team")
        return TeamConfig(roles=tuple(
            new_role if r.id == role_id else r for r in self.roles
        ))

    def keep(self, *role_ids: str) -> TeamConfig:
        """Return a new TeamConfig containing only the listed role IDs."""
        id_set = set(role_ids)
        missing = id_set - {r.id for r in self.roles}
        if missing:
            raise ValueError(f"Role IDs not in team: {missing}")
        return TeamConfig(roles=tuple(r for r in self.roles if r.id in id_set))

    # ------------------------------------------------------------------ #
    # Introspection                                                         #
    # ------------------------------------------------------------------ #

    @property
    def ids(self) -> list[str]:
        return [r.id for r in self.roles]

    def __len__(self) -> int:
        return len(self.roles)

    def __repr__(self) -> str:
        return f'TeamConfig([{", ".join(self.ids)}])'
