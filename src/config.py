"""
Configuration settings for L-frame pose estimation system.
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
SRC_DIR = PROJECT_ROOT / "src"
IMAGES_DIR = SRC_DIR / "images"
CALIBRATION_DIR = PROJECT_ROOT / "calibration" / "mono_results"

# File paths
CALIBRATION_FILE = CALIBRATION_DIR / "camera_parameters.json"
POSE_RESULTS_FILE = SRC_DIR / "lframe_pose_results.json"
VISUALIZATION_3D_FILE = SRC_DIR / "camera_poses_3d.html"

# Processing settings
class ProcessingConfig:
    DISPLAY_IMAGES = False  # Set to True to display each image, False for batch processing
    SAVE_VISUALIZATIONS = True  # Save visualization images to disk
    
    # PnP estimation parameters
    PNP_REPROJECTION_ERROR_THRESHOLD = 5.0  # pixels
    PNP_CONFIDENCE = 0.99
    PNP_FLAGS = "SOLVEPNP_ITERATIVE"  # or "SOLVEPNP_EPNP"
    
    # Marker detection parameters
    MIN_MARKERS_REQUIRED = 3

# L-frame geometry (in mm)
class LFrameGeometry:
    CORNER = [0.0, 0.0, 0.0]
    LONG_LEG_END = [100.0, 0.0, 0.0]
    SHORT_LEG_END = [0.0, 60.0, 0.0]
    MIDDLE_MARKER = [35.0, 0.0, 0.0]
    
    @classmethod
    def get_3d_points(cls):
        """Get L-frame 3D points as numpy array."""
        import numpy as np
        return np.array([
            cls.CORNER,
            cls.LONG_LEG_END,
            cls.SHORT_LEG_END,
            cls.MIDDLE_MARKER
        ], dtype=np.float32)

# Visualization settings
class VisualizationConfig:
    # Camera frustum settings
    FRUSTUM_SCALE = 100
    CAMERA_IMAGE_SIZE = (1440, 1080)  # width, height
    
    # Coordinate axes settings
    LFRAME_AXIS_SCALE = 80
    CAMERA_AXIS_SCALE = 50
    
    # Colors for different cameras
    CAMERA_COLORS = ['blue', 'purple', 'cyan', 'magenta', 'yellow', 'green', 'red']
    
    # 3D plot settings
    PLOT_WIDTH = 1200
    PLOT_HEIGHT = 800
    PLOT_TEMPLATE = 'plotly_white'
    PLOT_TITLE = 'Camera Poses and L-Frame Visualization'
