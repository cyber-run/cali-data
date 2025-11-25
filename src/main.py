#!/usr/bin/env python3
"""
L-Frame Camera Pose Estimation System

This is the main entry point for the L-frame pose estimation system.
It processes images, detects markers, estimates camera poses using PnP,
and creates comprehensive 3D visualizations.

Usage:
    python main.py

The system will:
1. Load camera calibration parameters
2. Process all images in the images directory
3. Detect L-frame markers in each image
4. Estimate camera pose using PnP algorithm
5. Save results to JSON file
6. Create interactive 3D visualization
7. Save 2D visualization images (optional)
"""

import os
import cv2
import numpy as np
from typing import Dict, Any

# Local imports
from config import (
    IMAGES_DIR, CALIBRATION_FILE, ProcessingConfig
)
from image_undistortion import load_camera_parameters, undistort_image
from lframe_marker_detection import detect_lframe_markers, _order_markers_for_lframe
from lframe_coordinate_visualization import draw_lframe_coordinate_system, draw_lframe_dimensions
from pose_estimation import (
    estimate_camera_pose, save_pose_results, print_pose_summary,
    calculate_camera_convergence_point, create_system_coordinate_frame,
    transform_poses_to_system_frame
)
from visualization_3d import create_3d_pose_visualization


def detect_markers_on_image(image: np.ndarray) -> np.ndarray:
    """
    Detect L-frame markers on an image array (not file path).
    
    Args:
        image: OpenCV image array
        
    Returns:
        image_points: Array of detected marker centers or None
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Detect circles using HoughCircles
    circles = cv2.HoughCircles(
        gray, 
        cv2.HOUGH_GRADIENT, 
        dp=1,           # Inverse ratio of accumulator resolution
        minDist=15,     # Minimum distance between circle centers
        param1=40,      # Upper threshold for edge detection
        param2=20,      # Accumulator threshold for center detection
        minRadius=12,   # Minimum circle radius
        maxRadius=18    # Maximum circle radius
    )
    
    image_points = None
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        
        # Filter circles to find the most likely L-frame markers
        filtered_circles = []
        for (x, y, r) in circles:
            if 8 <= r <= 20:  # Reasonable size for 8mm markers
                filtered_circles.append((x, y, r))
        
        if len(filtered_circles) >= ProcessingConfig.MIN_MARKERS_REQUIRED:
            # Order markers based on L-frame geometry
            selected_circles = _order_markers_for_lframe(filtered_circles)
            circles = np.array(selected_circles)
            
            # Extract just the center coordinates
            image_points = circles[:, :2].astype(np.float32)
            
            print(f"Detected {len(image_points)} L-frame markers:")
            for i, (x, y) in enumerate(image_points):
                print(f"  Marker {i}: ({x:.1f}, {y:.1f}) pixels")
        else:
            print(f"Found {len(filtered_circles)} suitable markers, need at least {ProcessingConfig.MIN_MARKERS_REQUIRED}")
            if len(filtered_circles) > 0:
                circles = np.array(filtered_circles)
                image_points = circles[:, :2].astype(np.float32)
    else:
        print("No circles detected!")
        
    return image_points


def process_single_image(image_path: str, 
                        camera_matrix: np.ndarray, 
                        dist_coeffs: np.ndarray) -> Dict[str, Any]:
    """
    Process a single image for pose estimation.
    
    Args:
        image_path: Path to the image file
        camera_matrix: Camera intrinsic matrix
        dist_coeffs: Camera distortion coefficients
        
    Returns:
        dict: Pose estimation result
    """
    image_name = os.path.basename(image_path)
    
    # Load and undistort image
    original_image = cv2.imread(image_path)
    if original_image is None:
        print(f"❌ Could not load image: {image_name}")
        return {'success': False, 'error': 'Could not load image'}
    
    undistorted_image = undistort_image(original_image, camera_matrix, dist_coeffs)
    
    # Detect markers
    points = detect_markers_on_image(undistorted_image)
    print(f"Detected {len(points) if points is not None else 0} markers")
    
    if points is not None and len(points) >= ProcessingConfig.MIN_MARKERS_REQUIRED:
        # Estimate camera pose using PnP
        pose_result = estimate_camera_pose(points, camera_matrix, dist_coeffs)
        
        if pose_result['success']:
            # Create and save visualization if enabled
            if ProcessingConfig.SAVE_VISUALIZATIONS:
                create_and_save_visualization(
                    undistorted_image, points, pose_result, 
                    camera_matrix, dist_coeffs, image_name
                )
            
            return pose_result
        else:
            print(f"❌ Pose estimation failed for {image_name}")
            return pose_result
    else:
        print(f"❌ Insufficient markers detected in {image_name} (need at least {ProcessingConfig.MIN_MARKERS_REQUIRED})")
        return {'success': False, 'error': 'Insufficient markers'}


def create_and_save_visualization(undistorted_image: np.ndarray,
                                 points: np.ndarray,
                                 pose_result: Dict[str, Any],
                                 camera_matrix: np.ndarray,
                                 dist_coeffs: np.ndarray,
                                 image_name: str) -> None:
    """
    Create and save 2D visualization for a single image.
    
    Args:
        undistorted_image: Undistorted input image
        points: Detected marker points
        pose_result: Pose estimation result
        camera_matrix: Camera intrinsic matrix
        dist_coeffs: Camera distortion coefficients
        image_name: Name of the image file
    """
    try:
        # Convert pose data back to numpy arrays for OpenCV
        rvec = np.array(pose_result['rvec'], dtype=np.float32)
        tvec = np.array(pose_result['tvec'], dtype=np.float32)
        
        # Draw coordinate system
        image_with_coords = draw_lframe_coordinate_system(
            undistorted_image.copy(), points, camera_matrix, dist_coeffs,
            rvec=rvec, tvec=tvec
        )
        
        # Draw L-frame dimensions
        image_with_dims = draw_lframe_dimensions(image_with_coords, points)
        
        # Add pose information text
        pose_info = pose_result['camera_pose_in_lframe']
        info_text = [
            f"Camera Position (mm): ({pose_info['position_mm']['x']:.1f}, {pose_info['position_mm']['y']:.1f}, {pose_info['position_mm']['z']:.1f})",
            f"Distance: {pose_info['distance_mm']:.1f} mm",
            f"Reprojection Error: {pose_result['reprojection_error']:.2f} px"
        ]
        
        y_offset = 30
        for i, text in enumerate(info_text):
            cv2.putText(image_with_dims, text, (10, y_offset + i*25), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Save visualization
        output_path = os.path.join(str(IMAGES_DIR.parent), f"pose_visualization_{image_name}")
        cv2.imwrite(output_path, image_with_dims)
        print(f"💾 Saved visualization: {output_path}")
        
        # Display if enabled
        if ProcessingConfig.DISPLAY_IMAGES:
            cv2.imshow(f"L-Frame Pose Estimation: {image_name}", image_with_dims)
            key = cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            if key == ord('q'):
                print("⏹️ User requested early exit")
                return True  # Signal to stop processing
                
    except Exception as e:
        print(f"❌ Error creating visualization for {image_name}: {e}")
    
    return False


def main():
    """Main entry point for the L-frame pose estimation system."""
    print("🚀 Starting L-Frame Camera Pose Estimation System")
    print("=" * 60)
    
    # Load camera calibration parameters
    try:
        camera_matrix, dist_coeffs = load_camera_parameters(str(CALIBRATION_FILE))
        print("✅ Loaded camera calibration parameters")
        print(f"Camera matrix:\n{camera_matrix}")
    except Exception as e:
        print(f"❌ Error loading calibration parameters: {e}")
        return 1
    
    # Get all image files
    image_files = [f for f in os.listdir(str(IMAGES_DIR)) if f.endswith('.png')]
    image_files.sort()
    
    if not image_files:
        print(f"❌ No PNG images found in {IMAGES_DIR}")
        return 1
    
    print(f"\n📁 Found {len(image_files)} images to process: {image_files}")
    
    # Process all images
    all_pose_results = {}
    early_exit = False
    
    for image_file in image_files:
        if early_exit:
            break
            
        image_path = os.path.join(str(IMAGES_DIR), image_file)
        print(f"\n{'='*60}")
        print(f"Processing: {image_file}")
        print(f"{'='*60}")
        
        # Process single image
        result = process_single_image(image_path, camera_matrix, dist_coeffs)
        
        if result.get('success', False):
            all_pose_results[image_file] = result
        
        # Check for early exit signal from visualization
        if ProcessingConfig.DISPLAY_IMAGES and result.get('early_exit', False):
            early_exit = True
    
    # Save and summarize results
    if all_pose_results:
        # Save results to JSON
        if save_pose_results(all_pose_results):
            print(f"\n🎉 Successfully processed {len(all_pose_results)}/{len(image_files)} images!")
        
        # Print summary
        print_pose_summary(all_pose_results)
        
        # Calculate convergence point
        convergence_info = calculate_camera_convergence_point(all_pose_results)
        
        # Create system coordinate frame
        system_frame = create_system_coordinate_frame(convergence_info, all_pose_results)
        
        # Transform poses to system coordinate frame
        if system_frame is not None:
            transformed_poses = transform_poses_to_system_frame(all_pose_results, system_frame)
            
            # Save transformed results
            combined_results = {
                'original_poses': all_pose_results,
                'system_frame': system_frame,
                'convergence_info': convergence_info,
                'transformed_poses': transformed_poses
            }
            
            # Save to enhanced results file
            enhanced_results_file = str(IMAGES_DIR.parent / "lframe_enhanced_results.json")
            try:
                # Convert numpy arrays to lists for JSON serialization
                def convert_numpy(obj):
                    if isinstance(obj, np.ndarray):
                        return obj.tolist()
                    elif isinstance(obj, np.integer):
                        return int(obj)
                    elif isinstance(obj, np.floating):
                        return float(obj)
                    elif isinstance(obj, dict):
                        return {key: convert_numpy(value) for key, value in obj.items()}
                    elif isinstance(obj, list):
                        return [convert_numpy(item) for item in obj]
                    else:
                        return obj
                
                serializable_results = convert_numpy(combined_results)
                
                with open(enhanced_results_file, 'w') as f:
                    import json
                    json.dump(serializable_results, f, indent=2)
                print(f"💾 Enhanced results saved to: {enhanced_results_file}")
            except Exception as e:
                print(f"⚠️ Could not save enhanced results: {e}")
        else:
            transformed_poses = all_pose_results
        
        # Create 3D visualization
        print(f"\n🎨 Creating 3D Plotly visualization...")
        try:
            create_3d_pose_visualization(all_pose_results, camera_matrix, convergence_info, system_frame)
            print(f"✅ 3D visualization created successfully!")
        except Exception as e:
            print(f"❌ Error creating 3D visualization: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"\n❌ No successful pose estimations from {len(image_files)} images")
        return 1
    
    print(f"\n🎯 L-Frame pose estimation completed successfully!")
    return 0


if __name__ == "__main__":
    exit(main())
