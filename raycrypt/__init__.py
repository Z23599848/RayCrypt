"""RayCrypt: experimental geometric ray-surface data representation engine.

This package implements a deterministic, pure-stdlib reference engine for
exploring ray-surface mappings, optical reflection/refraction rules, exact
unfolded-box ray aiming, and empirical perturbation sensitivity.

It is a research experiment, not a validated cryptosystem or compressor.
"""

from .codec import (
    BounceRecord,
    EncodedMessage,
    RaySegment,
    TraceResult,
    decode_rays,
    encode_message,
    trace_ray,
)
from .geometry import (
    AxisAlignedBox,
    HitRecord,
    Plane,
    intersect_ray_box,
    intersect_ray_plane,
    reflect_vector,
    refract_vector,
)
from .schema import (
    FaceConfig,
    GeometryConfig,
    LaserSettings,
    MetadataConfig,
    SceneConfig,
    ValidationError,
    load_scene,
    validate_scene,
)
from .sensitivity import (
    PerturbationTrial,
    SensitivityReport,
    analyze_angular_sensitivity,
    analyze_dimension_sensitivity,
)

__version__ = "0.1.0"

__all__ = [
    "AxisAlignedBox",
    "BounceRecord",
    "EncodedMessage",
    "FaceConfig",
    "GeometryConfig",
    "HitRecord",
    "LaserSettings",
    "MetadataConfig",
    "PerturbationTrial",
    "Plane",
    "RaySegment",
    "SceneConfig",
    "SensitivityReport",
    "TraceResult",
    "ValidationError",
    "__version__",
    "analyze_angular_sensitivity",
    "analyze_dimension_sensitivity",
    "decode_rays",
    "encode_message",
    "intersect_ray_box",
    "intersect_ray_plane",
    "load_scene",
    "reflect_vector",
    "refract_vector",
    "trace_ray",
    "validate_scene",
]
