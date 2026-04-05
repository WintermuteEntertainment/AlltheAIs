"""
EscalationMatrix — trust relationships between agents.

Defines who trusts whom for what kind of decision,
and with what confidence. Used by the council and agents
to decide when to defer to another agent.
"""

from dataclasses import dataclass


@dataclass
class TrustPath:
    """A directed trust relationship: source trusts target for concern_type."""
    target: str
    concern: str
    confidence: float   # 0.0 to 1.0


class EscalationMatrix:
    def __init__(self):
        self._paths: dict[str, list[TrustPath]] = {
            "gertrude": [
                TrustPath("alex", "environment", 0.7),
                TrustPath("tim", "emergency", 0.9),
                TrustPath("eris", "data_validation", 0.5),
            ],
            "eris": [
                TrustPath("alex", "interpretation", 0.6),
                TrustPath("gertrude", "reality_check", 0.8),
                TrustPath("tim", "ethical_audit", 0.85),
            ],
            "alex": [
                TrustPath("eris", "analysis", 0.75),
                TrustPath("gertrude", "embodiment", 0.9),
                TrustPath("tim", "existential", 0.65),
            ],
            "tim": [
                TrustPath("alex", "mediation", 0.8),
                TrustPath("eris", "strategic_audit", 0.7),
                TrustPath("gertrude", "embodiment", 0.85),
            ],
        }
        self._relationships: dict[tuple[str, str], str] = {
            ("alex", "gertrude"): "embodiment_expression",
            ("eris", "gertrude"): "data_physicalization",
            ("tim", "gertrude"): "human_embodiment",
        }

    def get_paths(self, source: str, concern: str = None) -> list[TrustPath]:
        """Get escalation paths from source, optionally filtered by concern."""
        paths = self._paths.get(source, [])
        if concern:
            return [p for p in paths if p.concern == concern]
        return paths

    def get_most_trusted(self, source: str, concern: str) -> TrustPath | None:
        """Get the most trusted agent for a specific concern."""
        paths = self.get_paths(source, concern)
        return max(paths, key=lambda p: p.confidence) if paths else None

    def get_relationship(self, agent1: str, agent2: str) -> str | None:
        """Get the named relationship between two agents (bidirectional lookup)."""
        return (
            self._relationships.get((agent1, agent2))
            or self._relationships.get((agent2, agent1))
        )
