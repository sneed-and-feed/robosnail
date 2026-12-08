"""RoboSnail: Embodied Robotics Spoke for Project DarkSnail."""

__version__ = "0.1.2"

from robosnail.arena import (
    ARENA_SIZE_BYTES,
    CDiagnosticsTelemetry,
    CRoboContactEdge,
    CRoboContactNode,
    RoboSnailArenaBridge,
)

__all__ = [
    "ARENA_SIZE_BYTES",
    "CDiagnosticsTelemetry",
    "CRoboContactEdge",
    "CRoboContactNode",
    "RoboSnailArenaBridge",
    "__version__",
]
