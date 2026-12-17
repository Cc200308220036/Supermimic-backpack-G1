"""Vision utilities for Unitree G1 (head RGB-D capture, button detection, pelvis-frame localization).

Pure kinematics helpers (`g1_vision.kinematics`) require only numpy so they can be imported
inside minimal deployment environments without pyzmq or OpenCV.
"""

from .kinematics import (
    D435_PITCH_RAD,
    R_D435_TO_OPTICAL,
    TORSO_D435_XYZ,
    WAIST_ROLL_ORIGIN,
    AnchorTransformResult,
    TransformResult,
    WaistState,
    pelvis_body_to_anchor_horiz_rotation,
    pelvis_to_optical_matrix,
    read_live_waist_state,
    rotate_normal_to_anchor_horiz,
    transform_camera_point,
    transform_camera_point_to_anchor_horiz,
)

__all__ = [
    "AnchorTransformResult",
    "ButtonDetection",
    "ButtonDetectorConfig",
    "CameraIntrinsics",
    "CameraMetadata",
    "D435_PITCH_RAD",
    "G1HeadCameraClient",
    "LocalizationOutput",
    "MultiFrameDetection",
    "R_D435_TO_OPTICAL",
    "RgbdFrame",
    "TORSO_D435_XYZ",
    "TransformResult",
    "WAIST_ROLL_ORIGIN",
    "WaistState",
    "annotate_detection",
    "detect_button",
    "detect_button_multiframe",
    "localize_once",
    "pelvis_body_to_anchor_horiz_rotation",
    "pelvis_to_optical_matrix",
    "read_live_waist_state",
    "rotate_normal_to_anchor_horiz",
    "transform_camera_point",
    "transform_camera_point_to_anchor_horiz",
]

_LAZY_EXPORTS = {
    "CameraIntrinsics": ".camera_client",
    "CameraMetadata": ".camera_client",
    "G1HeadCameraClient": ".camera_client",
    "RgbdFrame": ".camera_client",
    "ButtonDetection": ".button_detector",
    "ButtonDetectorConfig": ".button_detector",
    "MultiFrameDetection": ".button_detector",
    "annotate_detection": ".button_detector",
    "detect_button": ".button_detector",
    "detect_button_multiframe": ".button_detector",
    "LocalizationOutput": ".localize_button",
    "localize_once": ".localize_button",
}


def __getattr__(name: str):
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        from importlib import import_module

        module = import_module(mod_name, __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
