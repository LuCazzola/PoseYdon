from importlib.util import find_spec

__all__ = ["bvh", "framing", "gltf", "render", "scene"]
# `fbx` needs the Autodesk FBX SDK (the opt-in `fbx` group), so a star import loads it only when the SDK is there.
if find_spec("fbx"):
    __all__.insert(1, "fbx")
del find_spec
