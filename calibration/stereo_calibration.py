"""
Stereo Camera Calibration Module

This module contains all the logic for stereo camera calibration, including:
- Loading and processing image pairs
- Detecting checkerboard corners
- Calibrating individual cameras
- Performing stereo calibration
- Computing rectification transforms
- Calculating quality metrics
"""

import cv2
import numpy as np
import os
import glob
import json
from pathlib import Path
import time
from checkerboard import detect_checkerboard
import logging

# Configure logger for this module
logger = logging.getLogger(__name__)


class StereoCalibrator:
    def __init__(self, 
                 left_images_dir, 
                 right_images_dir, 
                 output_dir=None,
                 checkerboard_size=(9, 6), 
                 square_size=25.0,
                 image_extension='png'):
        """
        Initialize the stereo calibrator.
        
        Args:
            left_images_dir (str): Directory containing left camera images
            right_images_dir (str): Directory containing right camera images
            output_dir (str): Directory to save calibration results
            checkerboard_size (tuple): Number of inner corners (width, height)
            square_size (float): Size of checkerboard squares in mm
            image_extension (str): Image file extension
        """
        self.left_images_dir = left_images_dir
        self.right_images_dir = right_images_dir
        self.checkerboard_size = checkerboard_size
        self.square_size = square_size
        self.image_extension = image_extension
        
        # Set output directory
        if output_dir is None:
            self.output_dir = os.path.join(os.path.dirname(left_images_dir), "calibration_results")
        else:
            self.output_dir = output_dir
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Initialize calibration parameters
        self.left_camera_matrix = None
        self.left_dist_coeffs = None
        self.right_camera_matrix = None
        self.right_dist_coeffs = None
        self.R = None  # Rotation matrix between cameras
        self.T = None  # Translation vector between cameras
        self.E = None  # Essential matrix
        self.F = None  # Fundamental matrix
        
        # Rectification parameters
        self.R1 = None  # Rectification transform for left camera
        self.R2 = None  # Rectification transform for right camera
        self.P1 = None  # Projection matrix for left camera
        self.P2 = None  # Projection matrix for right camera
        self.Q = None   # Disparity-to-depth mapping matrix
        self.roi1 = None  # Region of interest in rectified left image
        self.roi2 = None  # Region of interest in rectified right image
        
        # Results storage
        self.image_pairs = []
        self.left_corners = []
        self.right_corners = []
        self.object_points = []
        self.reprojection_errors = []
        self.mean_error = None
        
        # Quality assessment metrics
        self.quality_metrics = {}
        
        # Calibration flags - Optimized setting based on testing
        self.stereo_calib_flags = cv2.CALIB_RATIONAL_MODEL
        
    def load_image_pairs(self):
        """
        Load all stereo image pairs from the specified directories.
        Images are sorted by name and paired based on their order in the sorted lists.
        
        Returns:
            int: Number of valid image pairs loaded
        """
        logger.debug("Loading image pairs.")
        
        # Get sorted lists of image files
        left_images = sorted(glob.glob(os.path.join(self.left_images_dir, f'*.{self.image_extension}')))
        right_images = sorted(glob.glob(os.path.join(self.right_images_dir, f'*.{self.image_extension}')))
        
        # Ensure an equal number of images for pairing
        num_pairs = min(len(left_images), len(right_images))
        if len(left_images) != len(right_images):
            logger.warning(f"Found {len(left_images)} left images and {len(right_images)} right images.")
            logger.info(f"Using {num_pairs} pairs based on sorted order.")
            left_images = left_images[:num_pairs]
            right_images = right_images[:num_pairs]

        # Pair images based on sorted order
        self.image_pairs = list(zip(left_images, right_images))
        
        logger.debug(f"Found {len(self.image_pairs)} image pairs")
        return len(self.image_pairs)
    
    def detect_checkerboard_corners(self, visualize=False):
        """
        Detect checkerboard corners in all image pairs using the 'checkerboard' library.
        
        Args:
            visualize (bool): Whether to visualize detected corners
            
        Returns:
            int: Number of image pairs with successfully detected corners
        """
        logger.info("Detecting checkerboard corners.")
        
        objp = np.zeros((self.checkerboard_size[0] * self.checkerboard_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.checkerboard_size[0], 0:self.checkerboard_size[1]].T.reshape(-1, 2)
        objp *= self.square_size
        
        self.object_points = []
        self.left_corners = []
        self.right_corners = []
        
        successful_pairs = 0
        detection_scores = {'left': [], 'right': []}

        for i, (left_path, right_path) in enumerate(self.image_pairs):
            left_img = cv2.imread(left_path)
            right_img = cv2.imread(right_path)

            if left_img is None:
                logger.warning(f"Could not load left image {left_path}. Skipping pair {i}.")
                continue
            if right_img is None:
                logger.warning(f"Could not load right image {right_path}. Skipping pair {i}.")
                continue

            # The 'checkerboard' library expects BGR images.
            # It handles grayscale conversion internally if needed, but BGR is fine.
            
            # Detect corners
            # The library returns (corners, score)
            # corners are (N, 1, 2) float32, score is float (0=good, 1=bad)
            # Ensure the image is not already grayscale, as the lib might expect 3 channels initially
            # Based on its example, it takes 'image' directly, which is usually BGR from imread.
            
            # Assuming detect_checkerboard expects (num_inner_corners_rows, num_inner_corners_cols)
            # self.checkerboard_size is (width, height) of inner corners.
            pattern_to_detect = (self.checkerboard_size[1], self.checkerboard_size[0])
            
            current_left_corners, left_score = detect_checkerboard(left_img, pattern_to_detect)
            current_right_corners, right_score = detect_checkerboard(right_img, pattern_to_detect)

            left_found = current_left_corners is not None
            right_found = current_right_corners is not None
            
            if left_score is not None: detection_scores['left'].append(left_score)
            if right_score is not None: detection_scores['right'].append(right_score)

            if left_found and right_found:
                # Ensure corners are float32 for OpenCV functions
                current_left_corners_f32 = np.array(current_left_corners, dtype=np.float32)
                current_right_corners_f32 = np.array(current_right_corners, dtype=np.float32)

                self.object_points.append(objp)
                self.left_corners.append(current_left_corners_f32) 
                self.right_corners.append(current_right_corners_f32) 
                successful_pairs += 1
                
                logger.debug(f"Pair {i}: Detected. L_score={left_score:.4f}, R_score={right_score:.4f}")

                if visualize and successful_pairs <= 5:
                    left_vis = left_img.copy()
                    right_vis = right_img.copy()
                    
                    # Debug prints removed here

                    cv2.drawChessboardCorners(left_vis, self.checkerboard_size, current_left_corners_f32, True)
                    cv2.drawChessboardCorners(right_vis, self.checkerboard_size, current_right_corners_f32, True)
                    
                    vis_path = os.path.join(self.output_dir, f"corners_cb_lib_{i:02d}.jpg")
                    vis_img = np.hstack((left_vis, right_vis))
                    cv2.imwrite(vis_path, vis_img)
                    logger.debug(f"Saved 'checkerboard' lib corner visualization to {vis_path}")
            else:
                reason = []
                if not left_found: reason.append(f"L_fail (score:{left_score})")
                if not right_found: reason.append(f"R_fail (score:{right_score})")
                logger.debug(f"Pair {i}: Detection failed. {', '.join(reason)}")


            if (i + 1) % 10 == 0 or i == len(self.image_pairs) - 1:
                logger.debug(f"Processed {i+1}/{len(self.image_pairs)} image pairs with 'checkerboard' lib, {successful_pairs} successful")
        
        logger.info(f"Successfully detected corners in {successful_pairs}/{len(self.image_pairs)} image pairs.")
        
        if len(self.image_pairs) > 0:
            self.quality_metrics['corner_detection_rate'] = successful_pairs / len(self.image_pairs)
            if detection_scores['left']:
                 self.quality_metrics['avg_left_detection_score'] = float(np.mean(detection_scores['left']))
            if detection_scores['right']:
                 self.quality_metrics['avg_right_detection_score'] = float(np.mean(detection_scores['right']))
        else:
            self.quality_metrics['corner_detection_rate'] = 0.0
        
        return successful_pairs
    
    def calibrate_individual_cameras(self):
        """
        Calibrate left and right cameras individually.
        
        Returns:
            tuple: (left_error, right_error) - RMS reprojection errors
        """
        logger.info("Calibrating individual cameras...")
        
        if not self.object_points: # Check if any corners were detected
            logger.error("Error: No object points available for individual camera calibration. Skipping.")
            self.quality_metrics['left_camera_error'] = -1.0 # Indicate failure
            self.quality_metrics['right_camera_error'] = -1.0
            return -1.0, -1.0

        # Image size (assuming all images have the same size)
        # Ensure image_pairs is not empty and refers to valid images
        if not self.image_pairs or not os.path.exists(self.image_pairs[0][0]):
            logger.error("Error: Cannot determine image size for calibration. Image pairs empty or first image missing.")
            self.quality_metrics['left_camera_error'] = -1.0 
            self.quality_metrics['right_camera_error'] = -1.0
            return -1.0, -1.0
            
        left_img = cv2.imread(self.image_pairs[0][0])
        img_size = (left_img.shape[1], left_img.shape[0])
        
        # Calibration flags for individual cameras - Optimized based on testing
        calib_flags = cv2.CALIB_FIX_ASPECT_RATIO + cv2.CALIB_ZERO_TANGENT_DIST + cv2.CALIB_RATIONAL_MODEL
        
        # Calibrate left camera
        left_ret, self.left_camera_matrix, self.left_dist_coeffs, self.left_rvecs, self.left_tvecs = cv2.calibrateCamera(
            self.object_points, self.left_corners, img_size, None, None, flags=calib_flags
        )
        
        # Calibrate right camera
        right_ret, self.right_camera_matrix, self.right_dist_coeffs, self.right_rvecs, self.right_tvecs = cv2.calibrateCamera(
            self.object_points, self.right_corners, img_size, None, None, flags=calib_flags
        )
        
        logger.info(f"Left camera calibration RMS error: {left_ret}")
        logger.info(f"Right camera calibration RMS error: {right_ret}")
        
        # Store individual camera errors as quality metrics
        self.quality_metrics['left_camera_error'] = float(left_ret)
        self.quality_metrics['right_camera_error'] = float(right_ret)
        
        return left_ret, right_ret
    
    def calibrate_stereo(self):
        """
        Perform stereo calibration to find the geometric relationship between cameras.
        
        Returns:
            float: RMS reprojection error
        """
        logger.info("Performing stereo calibration...")

        if not self.object_points: # Check if any corners were detected
            logger.error("Error: No object points available for stereo calibration. Skipping.")
            self.quality_metrics['stereo_calibration_error'] = -1.0 # Indicate failure
            self.mean_error = -1.0
            return -1.0
        
        if self.left_camera_matrix is None or self.right_camera_matrix is None:
             logger.error("Error: Individual camera calibration must be performed before stereo calibration. Skipping.")
             self.quality_metrics['stereo_calibration_error'] = -1.0
             self.mean_error = -1.0
             return -1.0

        # Image size
        left_img = cv2.imread(self.image_pairs[0][0])
        img_size = (left_img.shape[1], left_img.shape[0])
        
        # Stereo calibration
        ret, self.left_camera_matrix, self.left_dist_coeffs, \
            self.right_camera_matrix, self.right_dist_coeffs, \
            self.R, self.T, self.E, self.F = cv2.stereoCalibrate(
                self.object_points, self.left_corners, self.right_corners,
                self.left_camera_matrix, self.left_dist_coeffs,
                self.right_camera_matrix, self.right_dist_coeffs,
                img_size, flags=self.stereo_calib_flags
            )
        
        logger.info(f"Stereo calibration RMS error: {ret}")
        
        # Store the mean error
        self.mean_error = ret
        
        # Store stereo calibration error as a quality metric
        self.quality_metrics['stereo_calibration_error'] = float(ret)
        
        return ret
    
    def calculate_per_view_reprojection_errors(self):
        """
        Calculate reprojection error for each image pair individually using cv2.projectPoints.
        The error for each view is the average of RMS errors from left and right cameras.
        
        Returns:
            list: List of reprojection errors for each image pair
        """
        logger.info("Calculating per-view reprojection errors manually...")
        
        if not self.object_points or self.left_rvecs is None or self.right_rvecs is None:
            logger.warning("Warning: Insufficient data for manual per-view error calculation (object points or rvecs missing).")
            self.reprojection_errors = []
            self.quality_metrics.update({
                'min_reprojection_error': 0.0, 'max_reprojection_error': 0.0,
                'std_reprojection_error': 0.0,
                'mean_reprojection_error': float(self.mean_error) if self.mean_error is not None else 0.0,
                'calculated_mean_per_view_error': 0.0
            })
            return []

        errors_per_view = []
        num_points_per_pattern = self.checkerboard_size[0] * self.checkerboard_size[1]
        if num_points_per_pattern == 0: # Avoid division by zero if checkerboard size is invalid
            logger.error("Error: Checkerboard size results in zero points. Cannot calculate per-view errors.")
            # Populate with safe defaults as in the other early exit
            self.reprojection_errors = []
            self.quality_metrics.update({
                'min_reprojection_error': 0.0, 'max_reprojection_error': 0.0,
                'std_reprojection_error': 0.0,
                'mean_reprojection_error': float(self.mean_error) if self.mean_error is not None else 0.0,
                'calculated_mean_per_view_error': 0.0
            })
            return []
            
        sqrt_num_points = np.sqrt(num_points_per_pattern)

        for i in range(len(self.object_points)):
            # Left camera reprojection
            imgpoints_left_reprojected, _ = cv2.projectPoints(
                self.object_points[i], self.left_rvecs[i], self.left_tvecs[i],
                self.left_camera_matrix, self.left_dist_coeffs
            )
            # Correct RMS: sqrt(sum_sq_diff / N) = norm(sqrt(sum_sq_diff)) / sqrt(N)
            error_left = cv2.norm(self.left_corners[i], imgpoints_left_reprojected, cv2.NORM_L2) / sqrt_num_points
            
            # Right camera reprojection
            imgpoints_right_reprojected, _ = cv2.projectPoints(
                self.object_points[i], self.right_rvecs[i], self.right_tvecs[i],
                self.right_camera_matrix, self.right_dist_coeffs
            )
            error_right = cv2.norm(self.right_corners[i], imgpoints_right_reprojected, cv2.NORM_L2) / sqrt_num_points
            
            current_view_error = (error_left + error_right) / 2.0
            errors_per_view.append(current_view_error)
            logger.debug(f"Image pair {i}: Reprojection error L: {error_left:.4f}, R: {error_right:.4f}, Avg (monocular-based RMS): {current_view_error:.4f}")
        
        self.reprojection_errors = errors_per_view
        
        # Update quality metrics based on these monocular-based per-view RMS errors
        if self.reprojection_errors:
            self.quality_metrics['min_reprojection_error'] = float(np.min(self.reprojection_errors))
            self.quality_metrics['max_reprojection_error'] = float(np.max(self.reprojection_errors))
            self.quality_metrics['std_reprojection_error'] = float(np.std(self.reprojection_errors))
            self.quality_metrics['calculated_mean_per_view_error'] = float(np.mean(self.reprojection_errors))
        else:
            self.quality_metrics['min_reprojection_error'] = 0.0
            self.quality_metrics['max_reprojection_error'] = 0.0
            self.quality_metrics['std_reprojection_error'] = 0.0
            self.quality_metrics['calculated_mean_per_view_error'] = 0.0
        
        # self.mean_error (instance attribute) retains the overall RMS from stereoCalibrate.
        # self.quality_metrics['mean_reprojection_error'] should also reflect this stereo RMS.
        self.quality_metrics['mean_reprojection_error'] = float(self.mean_error) if self.mean_error is not None else 0.0
        
        return self.reprojection_errors
    
    def compute_rectification(self):
        """
        Compute rectification transforms.
        
        Returns:
            tuple: (roi1, roi2) - Regions of interest in rectified images
        """
        logger.info("Computing rectification transforms...")
        
        # Image size
        left_img = cv2.imread(self.image_pairs[0][0])
        img_size = (left_img.shape[1], left_img.shape[0])
        
        # Compute rectification transforms
        self.R1, self.R2, self.P1, self.P2, self.Q, self.roi1, self.roi2 = cv2.stereoRectify(
            self.left_camera_matrix, self.left_dist_coeffs,
            self.right_camera_matrix, self.right_dist_coeffs,
            img_size, self.R, self.T,
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.9
        )
        
        # Compute rectification maps
        self.left_map1, self.left_map2 = cv2.initUndistortRectifyMap(
            self.left_camera_matrix, self.left_dist_coeffs, self.R1, self.P1, img_size, cv2.CV_32FC1
        )
        
        self.right_map1, self.right_map2 = cv2.initUndistortRectifyMap(
            self.right_camera_matrix, self.right_dist_coeffs, self.R2, self.P2, img_size, cv2.CV_32FC1
        )
        
        # Calculate ROI overlap as a quality metric
        roi_overlap_area = self.calculate_roi_overlap(self.roi1, self.roi2)
        total_area = img_size[0] * img_size[1]
        roi_overlap_percentage = (roi_overlap_area / total_area) * 100
        
        self.quality_metrics['roi_overlap_percentage'] = float(roi_overlap_percentage)
        
        logger.info("Rectification transforms computed successfully")
        
        return self.roi1, self.roi2
    
    def calculate_roi_overlap(self, roi1, roi2):
        """
        Calculate the overlap area between two ROIs.
        
        Args:
            roi1: First ROI (x, y, width, height)
            roi2: Second ROI (x, y, width, height)
            
        Returns:
            float: Overlap area in pixels
        """
        # Extract coordinates
        x1, y1, w1, h1 = roi1
        x2, y2, w2, h2 = roi2
        
        # Calculate overlap
        x_overlap = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
        y_overlap = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
        
        # Calculate area
        overlap_area = x_overlap * y_overlap
        
        return overlap_area
    
    def calculate_epipolar_line_deviation(self, left_corners, right_corners, 
                                         left_map1, left_map2, right_map1, right_map2):
        """
        Calculate the deviation from perfect epipolar alignment after rectification.
        This version uses cv2.undistortPoints for more accurate rectification of points.
        
        Args:
            left_corners: Corners in left image (N, 1, 2) or (N, 2)
            right_corners: Corners in right image (N, 1, 2) or (N, 2)
            # left_map1, left_map2 are not directly used but kept for signature consistency if other usages expect them.
            # right_map1, right_map2 are not directly used.
            
        Returns:
            float: Mean vertical deviation in pixels
        """
        if self.left_camera_matrix is None or self.left_dist_coeffs is None or \
           self.R1 is None or self.P1 is None or \
           self.right_camera_matrix is None or self.right_dist_coeffs is None or \
           self.R2 is None or self.P2 is None:
            logger.warning("Warning: Missing calibration/rectification parameters for epipolar deviation calculation. Returning -1.")
            return -1.0

        # Ensure corners are (N, 1, 2) float32, as expected by cv2.undistortPoints
        lc = np.array(left_corners, dtype=np.float32).reshape(-1, 1, 2)
        rc = np.array(right_corners, dtype=np.float32).reshape(-1, 1, 2)
        
        # Rectify corner points using camera intrinsics, distortion, rectification transform, and new projection matrix
        # cv2.undistortPoints projects points to the normalized camera coordinate system after undistortion and rectification.
        # The P matrices (P1, P2) then project these to the rectified image plane.
        left_rectified_norm = cv2.undistortPoints(lc, self.left_camera_matrix, self.left_dist_coeffs, R=self.R1, P=self.P1)
        right_rectified_norm = cv2.undistortPoints(rc, self.right_camera_matrix, self.right_dist_coeffs, R=self.R2, P=self.P2)
        
        # left_rectified_norm and right_rectified_norm are (N, 1, 2)
        # We are interested in the y-coordinates (index 1 of the last dimension)
        left_y_coords = left_rectified_norm[:, 0, 1]
        right_y_coords = right_rectified_norm[:, 0, 1]
        
        # Calculate vertical deviations
        deviations = np.abs(left_y_coords - right_y_coords)
        
        mean_deviation = np.mean(deviations)
        logger.info(f"Calculated mean epipolar deviation (undistortPoints): {mean_deviation:.4f} pixels")
        
        return mean_deviation
    
    def visualize_rectification(self, num_pairs=5):
        """
        Visualize rectified image pairs with epipolar lines.
        
        Args:
            num_pairs (int): Number of image pairs to visualize
            
        Returns:
            list: Paths to saved rectification visualizations
        """
        logger.info("Visualizing rectification results...")
        
        # Select a subset of image pairs to visualize
        vis_pairs = min(num_pairs, len(self.image_pairs))
        indices = np.linspace(0, len(self.image_pairs) - 1, vis_pairs, dtype=int)
        
        # Store epipolar line deviations for quality assessment
        epipolar_deviations = []
        vis_paths = []
        
        for idx in indices:
            left_path, right_path = self.image_pairs[idx]
            
            # Load images
            left_img = cv2.imread(left_path)
            right_img = cv2.imread(right_path)
            
            # Rectify images
            left_rectified = cv2.remap(left_img, self.left_map1, self.left_map2, cv2.INTER_LINEAR)
            right_rectified = cv2.remap(right_img, self.right_map1, self.right_map2, cv2.INTER_LINEAR)
            
            # Draw horizontal lines for epipolar visualization
            height, width = left_img.shape[:2]
            line_interval = height // 20
            
            for y in range(0, height, line_interval):
                left_rectified = cv2.line(left_rectified, (0, y), (width, y), (0, 255, 0), 1)
                right_rectified = cv2.line(right_rectified, (0, y), (width, y), (0, 255, 0), 1)
            
            # Create side-by-side visualization
            vis_img = np.hstack((left_rectified, right_rectified))
            
            # Save visualization
            vis_path = os.path.join(self.output_dir, f"rectified_{idx:02d}.jpg")
            cv2.imwrite(vis_path, vis_img)
            vis_paths.append(vis_path)
            
            logger.debug(f"Saved rectification visualization to {vis_path}")
            
            # Calculate epipolar line deviation if corners are available for this pair
            if idx < len(self.left_corners):
                deviation = self.calculate_epipolar_line_deviation(
                    self.left_corners[idx], self.right_corners[idx],
                    self.left_map1, self.left_map2, self.right_map1, self.right_map2
                )
                epipolar_deviations.append(deviation)
        
        # Store epipolar line deviation as a quality metric
        if epipolar_deviations:
            self.quality_metrics['mean_epipolar_deviation'] = float(np.mean(epipolar_deviations))
            self.quality_metrics['max_epipolar_deviation'] = float(np.max(epipolar_deviations))
        
        return vis_paths
    
    def calculate_baseline_and_fov(self):
        """
        Calculate baseline distance and field of view.
        
        Returns:
            tuple: (baseline, horizontal_fov, vertical_fov)
        """
        # Calculate baseline (distance between cameras)
        baseline = np.linalg.norm(self.T)
        
        # Get image size
        left_img = cv2.imread(self.image_pairs[0][0])
        height, width = left_img.shape[:2]
        
        # Calculate FOV for left camera
        fx = self.left_camera_matrix[0, 0]
        fy = self.left_camera_matrix[1, 1]
        
        horizontal_fov = 2 * np.arctan(width / (2 * fx)) * 180 / np.pi
        vertical_fov = 2 * np.arctan(height / (2 * fy)) * 180 / np.pi
        
        # Store as quality metrics
        self.quality_metrics['baseline_mm'] = float(baseline)
        self.quality_metrics['horizontal_fov_degrees'] = float(horizontal_fov)
        self.quality_metrics['vertical_fov_degrees'] = float(vertical_fov)
        
        return baseline, horizontal_fov, vertical_fov
    
    def calculate_depth_resolution(self, distance=1000):
        """
        Calculate theoretical depth resolution at a given distance.
        
        Args:
            distance: Distance in mm
            
        Returns:
            float: Depth resolution in mm
        """
        # Get focal length and baseline
        fx = self.left_camera_matrix[0, 0]
        baseline = np.linalg.norm(self.T)
        
        # Assume 1 pixel disparity resolution
        disparity_resolution = 1.0
        
        # Calculate depth resolution
        depth_resolution = (distance**2) * disparity_resolution / (fx * baseline)
        
        # Store as quality metric
        self.quality_metrics[f'depth_resolution_at_{distance}mm'] = float(depth_resolution)
        
        return depth_resolution
    
    def assess_calibration_quality(self):
        """
        Perform comprehensive quality assessment of the calibration.
        
        Returns:
            dict: Quality assessment metrics
        """
        logger.info("Assessing calibration quality...")
        
        # Calculate baseline and FOV
        baseline, h_fov, v_fov = self.calculate_baseline_and_fov()
        logger.debug(f"Baseline: {baseline:.2f} mm")
        logger.debug(f"Horizontal FOV: {h_fov:.2f} degrees")
        logger.debug(f"Vertical FOV: {v_fov:.2f} degrees")
        
        # Calculate depth resolution at different distances
        for distance in [500, 1000, 2000, 5000]:
            depth_res = self.calculate_depth_resolution(distance)
            logger.debug(f"Depth resolution at {distance} mm: {depth_res:.2f} mm")
        
        # Calculate essential matrix condition number
        if self.E is not None:
            u, s, vh = np.linalg.svd(self.E)
            condition_number = s[0] / s[-1]
            self.quality_metrics['essential_matrix_condition'] = float(condition_number)
            logger.debug(f"Essential matrix condition number: {condition_number:.2f}")
        
        # Calculate camera matrix stability
        left_det = np.linalg.det(self.left_camera_matrix)
        right_det = np.linalg.det(self.right_camera_matrix)
        self.quality_metrics['left_camera_matrix_determinant'] = float(left_det)
        self.quality_metrics['right_camera_matrix_determinant'] = float(right_det)
        logger.debug(f"Left camera matrix determinant: {left_det:.2f}")
        logger.debug(f"Right camera matrix determinant: {right_det:.2f}")
        
        # Calculate overall quality score (weighted sum of normalized metrics)
        # Lower is better for error metrics, higher is better for others
        quality_score = (
            (1.0 - min(1.0, self.quality_metrics['stereo_calibration_error'])) * 0.5 +
            (min(1.0, self.quality_metrics['roi_overlap_percentage'] / 100)) * 0.3 +
            (min(1.0, self.quality_metrics['corner_detection_rate'])) * 0.2
        )
        
        self.quality_metrics['overall_quality_score'] = float(quality_score)
        logger.info(f"Overall quality score: {quality_score:.4f} (0-1, higher is better)")
        
        return self.quality_metrics
    
    def save_calibration_results(self):
        """
        Save all calibration results to JSON files.
        
        Returns:
            dict: Paths to saved files
        """
        logger.info("Saving calibration results...")
        
        # Create result paths dictionary
        result_paths = {}
        
        # Save quality metrics to JSON
        metrics_path = os.path.join(self.output_dir, "quality_metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(self.quality_metrics, f, indent=4)
        result_paths['quality_metrics'] = metrics_path
        
        # Save camera parameters to JSON
        camera_params = {
            'left_camera_matrix': self.left_camera_matrix.tolist(),
            'left_dist_coeffs': self.left_dist_coeffs.tolist(),
            'right_camera_matrix': self.right_camera_matrix.tolist(),
            'right_dist_coeffs': self.right_dist_coeffs.tolist()
        }
        camera_path = os.path.join(self.output_dir, "camera_parameters.json")
        with open(camera_path, 'w') as f:
            json.dump(camera_params, f, indent=4)
        result_paths['camera_parameters'] = camera_path
        
        # Save stereo parameters to JSON
        stereo_params = {
            'R': self.R.tolist(),
            'T': self.T.tolist(),
            'E': self.E.tolist(),
            'F': self.F.tolist()
        }
        stereo_path = os.path.join(self.output_dir, "stereo_parameters.json")
        with open(stereo_path, 'w') as f:
            json.dump(stereo_params, f, indent=4)
        result_paths['stereo_parameters'] = stereo_path
        
        # Save rectification parameters to JSON
        rect_params = {
            'R1': self.R1.tolist(),
            'R2': self.R2.tolist(),
            'P1': self.P1.tolist(),
            'P2': self.P2.tolist(),
            'Q': self.Q.tolist(),
            'roi1': self.roi1,
            'roi2': self.roi2
        }
        rect_path = os.path.join(self.output_dir, "rectification_parameters.json")
        with open(rect_path, 'w') as f:
            json.dump(rect_params, f, indent=4)
        result_paths['rectification_parameters'] = rect_path
        
        # Save reprojection errors to JSON
        error_data = {
            'reprojection_errors': self.reprojection_errors,
            'mean_error': self.mean_error
        }
        error_path = os.path.join(self.output_dir, "reprojection_errors.json")
        with open(error_path, 'w') as f:
            json.dump(error_data, f, indent=4)
        result_paths['reprojection_errors'] = error_path

        # Save corner data to JSON
        # Convert numpy arrays to lists for JSON serialization
        object_points_list = [op.tolist() for op in self.object_points]
        left_corners_list = [lc.tolist() for lc in self.left_corners]
        right_corners_list = [rc.tolist() for rc in self.right_corners]

        corner_data = {
            'object_points': object_points_list,
            'left_corners': left_corners_list,
            'right_corners': right_corners_list,
            'checkerboard_size': self.checkerboard_size, # Save for consistency
            'square_size': self.square_size # Save for consistency
        }
        corner_data_path = os.path.join(self.output_dir, "corner_data.json")
        with open(corner_data_path, 'w') as f:
            json.dump(corner_data, f, indent=4)
        result_paths['corner_data'] = corner_data_path
        
        logger.info(f"Calibration results saved to {self.output_dir}")
        
        return result_paths
    
    def run_calibration_pipeline(self, visualize=True, perform_outlier_rejection=True, outlier_rejection_std_dev_factor=2.0):
        """
        Run the complete stereo calibration pipeline.
        Optionally performs outlier rejection based on initial per-view errors.
        
        Args:
            visualize (bool): Whether to generate visualizations.
            perform_outlier_rejection (bool): Whether to perform outlier rejection.
            outlier_rejection_std_dev_factor (float): Factor for std dev in outlier threshold.
            
        Returns:
            dict: Calibration results and paths to saved files, or None if calibration fails.
        """
        start_time = time.time()
        
        # Step 1: Load image pairs
        self.load_image_pairs()
        if not self.image_pairs:
            logger.error("Error: No image pairs loaded. Exiting.")
            return None
            
        # Step 2: Detect checkerboard corners
        num_valid_pairs = self.detect_checkerboard_corners(visualize=visualize)
        if num_valid_pairs < 5: # Minimum pairs for calibration
            logger.error(f"Error: Not enough valid image pairs with detected corners ({num_valid_pairs} found, minimum 5 required). Exiting.")
            return None
            
        # Step 3: Calibrate individual cameras (initial pass)
        logger.info("=== Initial Individual Camera Calibration ===")
        self.calibrate_individual_cameras()
        
        # Step 4: Calculate initial per-view reprojection errors (monocular-based) for outlier detection
        logger.info("=== Initial Per-View Error Calculation for Outlier Detection ===")
        initial_per_view_errors = self.calculate_per_view_reprojection_errors() # This updates self.reprojection_errors internally

        # Step 5: Outlier Rejection
        if perform_outlier_rejection and initial_per_view_errors:
            mean_error = np.mean(initial_per_view_errors)
            std_dev_error = np.std(initial_per_view_errors)
            threshold = mean_error + outlier_rejection_std_dev_factor * std_dev_error
            
            indices_to_keep = [i for i, err in enumerate(initial_per_view_errors) if err < threshold]
            
            if len(indices_to_keep) < len(initial_per_view_errors):
                num_removed = len(initial_per_view_errors) - len(indices_to_keep)
                logger.info(f"=== Outlier Rejection: Removing {num_removed} pairs with error > {threshold:.4f} pixels ===")

                self.object_points = [self.object_points[i] for i in indices_to_keep]
                self.left_corners = [self.left_corners[i] for i in indices_to_keep]
                self.right_corners = [self.right_corners[i] for i in indices_to_keep]
                
                # Ensure rvecs/tvecs lists are also filtered if they exist and match length
                if self.left_rvecs and len(self.left_rvecs) == len(initial_per_view_errors):
                    self.left_rvecs = [self.left_rvecs[i] for i in indices_to_keep]
                    self.left_tvecs = [self.left_tvecs[i] for i in indices_to_keep]
                else: # Should not happen if calibrate_individual_cameras ran correctly
                    logger.warning("Warning: Left rvecs/tvecs not filtered due to mismatch or absence.")

                if self.right_rvecs and len(self.right_rvecs) == len(initial_per_view_errors):
                    self.right_rvecs = [self.right_rvecs[i] for i in indices_to_keep]
                    self.right_tvecs = [self.right_tvecs[i] for i in indices_to_keep]
                else: # Should not happen if calibrate_individual_cameras ran correctly
                    logger.warning("Warning: Right rvecs/tvecs not filtered due to mismatch or absence.")

                self.image_pairs = [self.image_pairs[i] for i in indices_to_keep]

                if len(self.object_points) < 5: # Check again after filtering
                    logger.error(f"Error: Not enough valid pairs ({len(self.object_points)}) remaining after outlier rejection. Exiting.")
                    return None

                # Re-calibrate individual cameras with filtered data
                logger.info("=== Re-running Individual Camera Calibration with Filtered Data ===")
                self.calibrate_individual_cameras() 
                # This re-populates self.left_rvecs, self.left_tvecs etc. with the correct length

            else:
                logger.info("=== Outlier Rejection: No outliers found or all pairs kept. ===")
        
        # Step 6: Perform stereo calibration (potentially with filtered data)
        logger.info("=== Stereo Calibration ===")
        stereo_error_rms = self.calibrate_stereo() # This sets self.mean_error to the stereo RMS
        
        # Step 7: Calculate final per-view reprojection errors (monocular-based)
        # This uses the latest rvecs/tvecs (possibly re-calculated) and updates self.reprojection_errors
        # and related quality_metrics (min,max,std,calculated_mean_per_view_error).
        # quality_metrics['mean_reprojection_error'] is updated based on self.mean_error (stereo RMS).
        logger.info("=== Final Per-View Error Calculation ===")
        self.calculate_per_view_reprojection_errors() 
        
        # Step 8: Compute rectification transforms
        self.compute_rectification()
        
        # Step 9: Visualize rectification results (optional)
        if visualize:
            self.visualize_rectification()
        
        # Step 10: Assess calibration quality
        self.assess_calibration_quality()
        
        # Step 11: Save calibration results
        result_paths = self.save_calibration_results()
        
        elapsed_time = time.time() - start_time
        logger.info(f"Calibration completed in {elapsed_time:.2f} seconds")
        # self.mean_error now holds the RMS from the final stereo calibration
        logger.info(f"Final Mean reprojection error (Stereo RMS): {self.mean_error:.4f} pixels") 
        
        if self.mean_error < 1.0: # Target for overall stereo system error
            logger.info("✅ Target achieved: Final Mean reprojection error (Stereo RMS) is less than 1 pixel")
        else:
            logger.info("❌ Target not achieved: Final Mean reprojection error (Stereo RMS) is greater than 1 pixel")
        
        results = {
            'mean_error': self.mean_error, # This is the stereo RMS
            'quality_metrics': self.quality_metrics,
            'result_paths': result_paths,
            'elapsed_time': elapsed_time,
            'num_initial_pairs': num_valid_pairs,
            'num_final_pairs': len(self.object_points)
        }
        
        return results

def create_checkerboard_rectangle(object_points, width=9, height=6, square_size=25.0):
    """
    Create a rectangle representing the checkerboard in 3D space.
    
    Args:
        object_points: 3D object points
        width: Number of inner corners in width
        height: Number of inner corners in height
        square_size: Size of checkerboard squares in mm
        
    Returns:
        np.ndarray: 3D coordinates of the rectangle corners
    """
    # Calculate the actual width and height of the checkerboard
    # The checkerboard has (width x height) inner corners, which means (width+1) x (height+1) squares
    board_width = (width + 1) * square_size
    board_height = (height + 1) * square_size
    
    # Create the rectangle corners in the checkerboard coordinate system
    # The object points are defined with Z=0, so we'll use that plane
    rectangle = np.array([
        [-square_size, -square_size, 0],  # Bottom-left
        [board_width, -square_size, 0],   # Bottom-right
        [board_width, board_height, 0],   # Top-right
        [-square_size, board_height, 0]   # Top-left
    ], dtype=np.float32)
    
    return rectangle

def triangulate_checkerboards(object_points, left_corners, right_corners, calib_data, checkerboard_size=(9, 6), square_size=25.0):
    """
    Triangulate 3D positions of checkerboards from 2D corner points.
    
    Args:
        object_points: List of object points
        left_corners: List of corner points in left images
        right_corners: List of corner points in right images
        calib_data: Calibration data dictionary
        checkerboard_size: Size of the checkerboard (width, height)
        square_size: Size of checkerboard squares in mm
        
    Returns:
        list: List of 3D checkerboard positions and orientations
    """
    # Extract calibration data
    left_K = calib_data['left_K']
    right_K = calib_data['right_K']
    R = calib_data['R']
    T = calib_data['T']
    
    # Compute projection matrices
    left_P = np.hstack((left_K, np.zeros((3, 1))))
    right_P = np.hstack((right_K @ R, right_K @ T))
    
    # Check if object_points is empty
    if not object_points:
        logger.error("Error: No object points found for triangulation. Skipping checkerboard triangulation.")
        return []

    # Create checkerboard rectangle template
    checkerboard_rect = create_checkerboard_rectangle(
        object_points[0], width=checkerboard_size[0], height=checkerboard_size[1], square_size=square_size
    )
    
    # Initialize list for 3D checkerboard positions
    checkerboard_positions = []
    
    # Triangulate each checkerboard
    for i in range(len(object_points)):
        # Get corner points
        left_pts = left_corners[i].reshape(-1, 2)
        right_pts = right_corners[i].reshape(-1, 2)
        
        # Triangulate points
        points_4d = cv2.triangulatePoints(left_P, right_P, left_pts.T, right_pts.T)
        
        # Convert to 3D homogeneous coordinates
        points_3d = points_4d[:3, :] / points_4d[3, :]
        points_3d = points_3d.T
        
        # Find the transformation from object space to world space
        # We'll use the first few points to estimate the pose
        # This is a simplified approach - in a real application, you'd use solvePnP
        src_pts = object_points[i].copy()  # Use all points
        dst_pts = points_3d.copy()         # Use all corresponding triangulated points
        
        # Compute centroid
        src_centroid = np.mean(src_pts, axis=0) # Centroid of all ideal points
        dst_centroid = np.mean(dst_pts, axis=0) # Centroid of all triangulated points
        
        # Center the points
        src_centered = src_pts - src_centroid
        dst_centered = dst_pts - dst_centroid
        
        # Compute rotation using SVD
        H = src_centered.T @ dst_centered
        U, S, Vt = np.linalg.svd(H)
        R_est = Vt.T @ U.T
        
        # Ensure proper rotation matrix (det=1)
        if np.linalg.det(R_est) < 0:
            Vt[-1, :] *= -1
            R_est = Vt.T @ U.T
        
        # Compute translation
        t_est = dst_centroid - R_est @ src_centroid
        
        # Transform the checkerboard rectangle to world space
        rect_world = (R_est @ checkerboard_rect.T).T + t_est
        
        # Calculate checkerboard center
        center = np.mean(rect_world, axis=0)
        
        # Store checkerboard position and orientation
        checkerboard_positions.append({
            'center': center,
            'corners': rect_world,
            'points_3d': points_3d,
            'R': R_est,
            't': t_est
        })
    
    return checkerboard_positions
