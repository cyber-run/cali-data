import cv2
import numpy as np
import os
import glob
import json
import logging
import time
from pathlib import Path
from checkerboard import detect_checkerboard
from visualization import visualize_mono_calibration_results

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')


class MonoCalibrator:
    def __init__(self, 
                 images_dir, 
                 output_dir=None,
                 checkerboard_size=(8, 11), 
                 square_size=25.0,
                 image_extension='png'):
        """
        Initialize the mono calibrator.
        
        Args:
            images_dir (str): Directory containing calibration images
            output_dir (str): Directory to save calibration results
            checkerboard_size (tuple): Number of inner corners (width, height)
            square_size (float): Size of checkerboard squares in mm
            image_extension (str): Image file extension
        """
        self.images_dir = images_dir
        self.checkerboard_size = checkerboard_size
        self.square_size = square_size
        self.image_extension = image_extension
        
        # Set output directory
        if output_dir is None:
            self.output_dir = os.path.join(os.path.dirname(images_dir), "mono_calibration_results")
        else:
            self.output_dir = output_dir
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Initialize calibration parameters
        self.camera_matrix = None
        self.dist_coeffs = None
        self.rvecs = None
        self.tvecs = None
        
        # Results storage
        self.image_paths = []
        self.corners = []
        self.object_points = []
        self.reprojection_errors = []
        self.mean_error = None
        
        # Quality assessment metrics
        self.quality_metrics = {}
        
        # Calibration flags
        self.calib_flags = cv2.CALIB_FIX_ASPECT_RATIO + cv2.CALIB_ZERO_TANGENT_DIST + cv2.CALIB_RATIONAL_MODEL

    def load_images(self):
        """
        Load all calibration images from the specified directory.
        
        Returns:
            int: Number of valid images loaded
        """
        logger.debug("Loading calibration images.")
        
        # Get sorted list of image files
        self.image_paths = sorted(glob.glob(os.path.join(self.images_dir, f'*.{self.image_extension}')))
        
        logger.debug(f"Found {len(self.image_paths)} images")
        return len(self.image_paths)

    def detect_checkerboard_corners(self, visualize=False):
        """
        Detect checkerboard corners in all images.
        
        Args:
            visualize (bool): Whether to visualize detected corners
            
        Returns:
            int: Number of images with successfully detected corners
        """
        logger.info("Detecting checkerboard corners.")
        
        objp = np.zeros((self.checkerboard_size[0] * self.checkerboard_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.checkerboard_size[0], 0:self.checkerboard_size[1]].T.reshape(-1, 2)
        objp *= self.square_size
        
        self.object_points = []
        self.corners = []
        
        successful_detections = 0
        detection_scores = []

        for i, image_path in enumerate(self.image_paths):
            img = cv2.imread(image_path)

            # boost contrast if needed
            if img is not None and np.mean(img) < 100:
                img = cv2.convertScaleAbs(img, alpha=1.5, beta=0)

            if img is None:
                logger.warning(f"Could not load image {image_path}. Skipping.")
                continue

            # Detect corners using the checkerboard library
            pattern_to_detect = (self.checkerboard_size[1], self.checkerboard_size[0])
            current_corners, score = detect_checkerboard(img, pattern_to_detect)

            found = current_corners is not None
            
            if score is not None:
                detection_scores.append(score)

            if found:
                # Ensure corners are float32 for OpenCV functions
                current_corners_f32 = np.array(current_corners, dtype=np.float32)

                self.object_points.append(objp)
                self.corners.append(current_corners_f32)
                successful_detections += 1
                
                logger.debug(f"Image {i}: Detected. Score={score:.4f}")

                if visualize and successful_detections <= 5:
                    img_vis = img.copy()
                    cv2.drawChessboardCorners(img_vis, self.checkerboard_size, current_corners_f32, True)
                    
                    vis_path = os.path.join(self.output_dir, f"corners_{i:02d}.jpg")
                    cv2.imwrite(vis_path, img_vis)
                    logger.debug(f"Saved corner visualization to {vis_path}")
            else:
                logger.debug(f"Image {i}: Detection failed. Score:{score}")

            if (i + 1) % 10 == 0 or i == len(self.image_paths) - 1:
                logger.debug(f"Processed {i+1}/{len(self.image_paths)} images, {successful_detections} successful")
        
        logger.info(f"Successfully detected corners in {successful_detections}/{len(self.image_paths)} images.")
        
        # Store quality metrics
        if len(self.image_paths) > 0:
            self.quality_metrics['corner_detection_rate'] = successful_detections / len(self.image_paths)
            if detection_scores:
                self.quality_metrics['avg_detection_score'] = float(np.mean(detection_scores))
        else:
            self.quality_metrics['corner_detection_rate'] = 0.0
        
        return successful_detections

    def calibrate_camera(self):
        """
        Perform camera calibration.
        
        Returns:
            float: RMS reprojection error
        """
        logger.info("Performing camera calibration...")

        if not self.object_points:
            logger.error("Error: No object points available for calibration. Skipping.")
            self.quality_metrics['calibration_error'] = -1.0
            self.mean_error = -1.0
            return -1.0

        if not self.image_paths or not os.path.exists(self.image_paths[0]):
            logger.error("Error: Cannot determine image size for calibration.")
            self.quality_metrics['calibration_error'] = -1.0
            self.mean_error = -1.0
            return -1.0
            
        # Get image size
        img = cv2.imread(self.image_paths[0])
        img_size = (img.shape[1], img.shape[0])
        
        # Perform calibration
        ret, self.camera_matrix, self.dist_coeffs, self.rvecs, self.tvecs = cv2.calibrateCamera(
            self.object_points, self.corners, img_size, None, None, flags=self.calib_flags
        )
        
        logger.info(f"Camera calibration RMS error: {ret}")
        
        # Store the mean error
        self.mean_error = ret
        
        # Store calibration error as a quality metric
        self.quality_metrics['calibration_error'] = float(ret)
        
        return ret

    def calculate_per_view_reprojection_errors(self):
        """
        Calculate reprojection error for each image individually.
        
        Returns:
            list: List of reprojection errors for each image
        """
        logger.info("Calculating per-view reprojection errors...")
        
        if not self.object_points or self.rvecs is None:
            logger.warning("Warning: Insufficient data for per-view error calculation.")
            self.reprojection_errors = []
            self.quality_metrics.update({
                'min_reprojection_error': 0.0,
                'max_reprojection_error': 0.0,
                'std_reprojection_error': 0.0,
                'calculated_mean_per_view_error': 0.0
            })
            return []

        errors_per_view = []
        num_points_per_pattern = self.checkerboard_size[0] * self.checkerboard_size[1]
        if num_points_per_pattern == 0:
            logger.error("Error: Checkerboard size results in zero points.")
            self.reprojection_errors = []
            return []
            
        sqrt_num_points = np.sqrt(num_points_per_pattern)

        for i in range(len(self.object_points)):
            # Reproject points
            imgpoints_reprojected, _ = cv2.projectPoints(
                self.object_points[i], self.rvecs[i], self.tvecs[i],
                self.camera_matrix, self.dist_coeffs
            )
            
            error = cv2.norm(self.corners[i], imgpoints_reprojected, cv2.NORM_L2) / sqrt_num_points
            errors_per_view.append(error)
            logger.debug(f"Image {i}: Reprojection error: {error:.4f}")
        
        self.reprojection_errors = errors_per_view
        
        # Update quality metrics
        if self.reprojection_errors:
            self.quality_metrics['min_reprojection_error'] = float(np.min(self.reprojection_errors))
            self.quality_metrics['max_reprojection_error'] = float(np.max(self.reprojection_errors))
            self.quality_metrics['std_reprojection_error'] = float(np.std(self.reprojection_errors))
            self.quality_metrics['calculated_mean_per_view_error'] = float(np.mean(self.reprojection_errors))
        
        self.quality_metrics['mean_reprojection_error'] = float(self.mean_error) if self.mean_error is not None else 0.0
        
        return self.reprojection_errors

    def calculate_fov(self):
        """
        Calculate field of view.
        
        Returns:
            tuple: (horizontal_fov, vertical_fov)
        """
        # Get image size
        img = cv2.imread(self.image_paths[0])
        height, width = img.shape[:2]
        
        # Calculate FOV
        fx = self.camera_matrix[0, 0]
        fy = self.camera_matrix[1, 1]
        
        horizontal_fov = 2 * np.arctan(width / (2 * fx)) * 180 / np.pi
        vertical_fov = 2 * np.arctan(height / (2 * fy)) * 180 / np.pi
        
        # Store as quality metrics
        self.quality_metrics['horizontal_fov_degrees'] = float(horizontal_fov)
        self.quality_metrics['vertical_fov_degrees'] = float(vertical_fov)
        
        return horizontal_fov, vertical_fov

    def assess_calibration_quality(self):
        """
        Perform comprehensive quality assessment of the calibration.
        
        Returns:
            dict: Quality assessment metrics
        """
        logger.info("Assessing calibration quality...")
        
        # Calculate FOV
        h_fov, v_fov = self.calculate_fov()
        logger.debug(f"Horizontal FOV: {h_fov:.2f} degrees")
        logger.debug(f"Vertical FOV: {v_fov:.2f} degrees")
        
        # Calculate camera matrix stability
        det = np.linalg.det(self.camera_matrix)
        self.quality_metrics['camera_matrix_determinant'] = float(det)
        logger.debug(f"Camera matrix determinant: {det:.2f}")
        
        # Calculate overall quality score
        quality_score = (
            (1.0 - min(1.0, self.quality_metrics['calibration_error'])) * 0.6 +
            (min(1.0, self.quality_metrics['corner_detection_rate'])) * 0.4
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
        
        result_paths = {}
        
        # Save quality metrics
        metrics_path = os.path.join(self.output_dir, "quality_metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(self.quality_metrics, f, indent=4)
        result_paths['quality_metrics'] = metrics_path
        
        # Save camera parameters
        camera_params = {
            'camera_matrix': self.camera_matrix.tolist(),
            'dist_coeffs': self.dist_coeffs.tolist()
        }
        camera_path = os.path.join(self.output_dir, "camera_parameters.json")
        with open(camera_path, 'w') as f:
            json.dump(camera_params, f, indent=4)
        result_paths['camera_parameters'] = camera_path
        
        # Save reprojection errors
        error_data = {
            'reprojection_errors': self.reprojection_errors,
            'mean_error': self.mean_error
        }
        error_path = os.path.join(self.output_dir, "reprojection_errors.json")
        with open(error_path, 'w') as f:
            json.dump(error_data, f, indent=4)
        result_paths['reprojection_errors'] = error_path

        # Save corner data
        object_points_list = [op.tolist() for op in self.object_points]
        corners_list = [c.tolist() for c in self.corners]

        corner_data = {
            'object_points': object_points_list,
            'corners': corners_list,
            'checkerboard_size': self.checkerboard_size,
            'square_size': self.square_size
        }
        corner_data_path = os.path.join(self.output_dir, "corner_data.json")
        with open(corner_data_path, 'w') as f:
            json.dump(corner_data, f, indent=4)
        result_paths['corner_data'] = corner_data_path
        
        logger.info(f"Calibration results saved to {self.output_dir}")
        
        return result_paths

    def run_calibration_pipeline(self, visualize=True, perform_outlier_rejection=True, outlier_rejection_std_dev_factor=2.0):
        """
        Run the complete mono calibration pipeline.
        
        Args:
            visualize (bool): Whether to generate visualizations
            perform_outlier_rejection (bool): Whether to perform outlier rejection
            outlier_rejection_std_dev_factor (float): Factor for std dev in outlier threshold
            
        Returns:
            dict: Calibration results and paths to saved files, or None if calibration fails
        """
        start_time = time.time()
        
        # Step 1: Load images
        self.load_images()
        if not self.image_paths:
            logger.error("Error: No images loaded. Exiting.")
            return None
            
        # Step 2: Detect checkerboard corners
        num_valid_images = self.detect_checkerboard_corners(visualize=visualize)
        if num_valid_images < 5:
            logger.error(f"Error: Not enough valid images with detected corners ({num_valid_images} found, minimum 5 required). Exiting.")
            return None
            
        # Step 3: Initial calibration
        logger.info("=== Initial Camera Calibration ===")
        self.calibrate_camera()
        
        # Step 4: Calculate initial per-view errors for outlier detection
        logger.info("=== Initial Per-View Error Calculation ===")
        initial_per_view_errors = self.calculate_per_view_reprojection_errors()

        # Step 5: Outlier Rejection
        if perform_outlier_rejection and initial_per_view_errors:
            mean_error = np.mean(initial_per_view_errors)
            std_dev_error = np.std(initial_per_view_errors)
            threshold = mean_error + outlier_rejection_std_dev_factor * std_dev_error
            
            indices_to_keep = [i for i, err in enumerate(initial_per_view_errors) if err < threshold]
            
            if len(indices_to_keep) < len(initial_per_view_errors):
                num_removed = len(initial_per_view_errors) - len(indices_to_keep)
                logger.info(f"=== Outlier Rejection: Removing {num_removed} images with error > {threshold:.4f} pixels ===")

                self.object_points = [self.object_points[i] for i in indices_to_keep]
                self.corners = [self.corners[i] for i in indices_to_keep]
                self.image_paths = [self.image_paths[i] for i in indices_to_keep]

                if len(self.object_points) < 5:
                    logger.error(f"Error: Not enough valid images ({len(self.object_points)}) remaining after outlier rejection. Exiting.")
                    return None

                # Re-calibrate with filtered data
                logger.info("=== Re-running Camera Calibration with Filtered Data ===")
                self.calibrate_camera()

            else:
                logger.info("=== Outlier Rejection: No outliers found or all images kept. ===")
        
        # Step 6: Calculate final per-view errors
        logger.info("=== Final Per-View Error Calculation ===")
        self.calculate_per_view_reprojection_errors()
        
        # Step 7: Assess calibration quality
        self.assess_calibration_quality()
        
        # Step 8: Save calibration results
        result_paths = self.save_calibration_results()
        
        # Step 9: Generate visualizations (optional)
        if visualize:
            logger.info("=== Generating Visualizations ===")
            try:
                fig = visualize_mono_calibration_results(self.output_dir)
                if fig is not None:
                    logger.info("✅ Visualizations generated successfully")
                else:
                    logger.warning("⚠️ Visualization generation failed")
            except Exception as e:
                logger.exception(f"Error during visualization generation: {e}")
        
        elapsed_time = time.time() - start_time
        
        logger.info(f"Calibration completed in {elapsed_time:.2f} seconds")
        logger.info(f"Final Mean reprojection error: {self.mean_error:.4f} pixels")
        
        if self.mean_error < 0.5:
            logger.info("✅ Target achieved: Mean reprojection error is less than 0.5 pixels")
        else:
            logger.info("❌ Target not achieved: Mean reprojection error is greater than 0.5 pixels")
        
        results = {
            'mean_error': self.mean_error,
            'quality_metrics': self.quality_metrics,
            'result_paths': result_paths,
            'elapsed_time': elapsed_time,
            'num_initial_images': num_valid_images,
            'num_final_images': len(self.object_points)
        }
        
        return results