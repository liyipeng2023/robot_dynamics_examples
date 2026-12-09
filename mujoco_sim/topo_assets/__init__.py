"""
topo_assets: Realistic 3D CAD meshes, MuJoCo MJCF scene builders, and
heavy-duty 6-DOF industrial carrier arm assembly controller for
RDL Dynamic Topology Reconstruction showcase.
"""

from .mesh_generator import ensure_meshes, get_mesh_dir, load_mesh_assets
from .scene_builder import (
    SCENE_UR_SERIAL,
    SCENE_DUAL_BRANCH,
    SCENE_X_QUAD_BRANCH,
    SCENE_DISPLAY_NAMES,
    CARRIER_BASE_POS,
    TABLE_CENTER_POS,
    build_scene_xml,
    get_scene_assembly_spec,
)
from .carrier_controller import CarrierAssemblyController

__all__ = [
    "ensure_meshes",
    "get_mesh_dir",
    "load_mesh_assets",
    "SCENE_UR_SERIAL",
    "SCENE_DUAL_BRANCH",
    "SCENE_X_QUAD_BRANCH",
    "SCENE_DISPLAY_NAMES",
    "CARRIER_BASE_POS",
    "TABLE_CENTER_POS",
    "build_scene_xml",
    "get_scene_assembly_spec",
    "CarrierAssemblyController",
]
