"""
Camera pose estimation using PnP (Perspective-n-Point) algorithm.

This module handles:
- 3D geometry definition for L-frame markers
- PnP pose estimation with RANSAC
- Camera pose conversion from L-frame coordinates
- Result validation and error calculation
"""

import cv2
import numpy as np
import json
from typing import Dict, Tuple, Optional, Any, List
from config import LFrameGeometry, ProcessingConfig


def get_pnp_flags(flag_name: str) -> int:
    """Convert flag name to OpenCV constant."""
    flag_map = {
        'SOLVEPNP_ITERATIVE': cv2.SOLVEPNP_ITERATIVE,
        'SOLVEPNP_EPNP': cv2.SOLVEPNP_EPNP,
        'SOLVEPNP_P3P': cv2.SOLVEPNP_P3P,
        'SOLVEPNP_DLS': cv2.SOLVEPNP_DLS,
        'SOLVEPNP_UPNP': cv2.SOLVEPNP_UPNP,
        'SOLVEPNP_AP3P': cv2.SOLVEPNP_AP3P
    }
    return flag_map.get(flag_name, cv2.SOLVEPNP_ITERATIVE)


def estimate_camera_pose(image_points: np.ndarray, 
                        camera_matrix: np.ndarray, 
                        dist_coeffs: np.ndarray) -> Dict[str, Any]:
    """
    Estimate camera pose relative to L-frame using PnP.
    
    Args:
        image_points: Detected marker centers (N, 2)
        camera_matrix: Camera intrinsic matrix (3, 3)
        dist_coeffs: Camera distortion coefficients
        
    Returns:
        dict: Contains success flag, pose data, and reprojection error
    """
    # Get corresponding 3D points
    object_points_3d = LFrameGeometry.get_3d_points()
    
    # Use only the detected markers
    n_detected = len(image_points)
    object_points = object_points_3d[:n_detected]
    
    print(f"Using {n_detected} markers for PnP estimation")
    print(f"3D points:\n{object_points}")
    print(f"2D points:\n{image_points}")
    
    # Solve PnP with RANSAC for robustness
    pnp_flags = get_pnp_flags(ProcessingConfig.PNP_FLAGS)
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points, 
        image_points, 
        camera_matrix, 
        dist_coeffs,
        flags=pnp_flags,
        reprojectionError=ProcessingConfig.PNP_REPROJECTION_ERROR_THRESHOLD,
        confidence=ProcessingConfig.PNP_CONFIDENCE
    )
    
    result = {
        'success': success,
        'rvec': None,
        'tvec': None,
        'reprojection_error': float('inf'),
        'inliers': None,
        'camera_pose_in_lframe': None
    }
    
    if success and rvec is not None and tvec is not None:
        # Calculate reprojection error
        projected_points, _ = cv2.projectPoints(
            object_points, rvec, tvec, camera_matrix, dist_coeffs
        )
        projected_points = projected_points.reshape(-1, 2)
        reprojection_errors = np.linalg.norm(image_points - projected_points, axis=1)
        mean_reprojection_error = np.mean(reprojection_errors)
        
        # Convert L-frame pose in camera coordinates to camera pose in global frame
        camera_pose = convert_lframe_pose_to_camera_pose(rvec, tvec)
        
        result.update({
            'rvec': rvec.flatten().tolist(),
            'tvec': tvec.flatten().tolist(),
            'reprojection_error': float(mean_reprojection_error),
            'inliers': inliers.flatten().tolist() if inliers is not None else list(range(n_detected)),
            'camera_pose_in_lframe': camera_pose
        })
        
        print(f"✅ PnP Success! Reprojection error: {mean_reprojection_error:.2f} pixels")
        print(f"Camera position in L-frame: ({camera_pose['position_mm']['x']:.1f}, "
              f"{camera_pose['position_mm']['y']:.1f}, {camera_pose['position_mm']['z']:.1f}) mm")
        print(f"Distance from L-frame origin: {camera_pose['distance_mm']:.1f} mm")
    else:
        print("❌ PnP estimation failed")
    
    return result


def convert_lframe_pose_to_camera_pose(rvec: np.ndarray, tvec: np.ndarray) -> Dict[str, Any]:
    """
    Convert L-frame pose in camera coordinates to camera pose in global (L-frame) coordinates.
    
    Args:
        rvec: Rotation vector of L-frame in camera coordinates
        tvec: Translation vector of L-frame in camera coordinates
        
    Returns:
        dict: Camera pose information in L-frame coordinates
    """
    # Convert rotation vector to matrix
    R_lframe_in_camera, _ = cv2.Rodrigues(rvec)
    t_lframe_in_camera = tvec.reshape(3, 1)
    
    # Camera pose in global (L-frame) coordinates is the inverse transformation
    R_camera_in_lframe = R_lframe_in_camera.T
    t_camera_in_lframe = -R_camera_in_lframe @ t_lframe_in_camera
    
    # Convert rotation matrix back to rotation vector for storage
    rvec_camera, _ = cv2.Rodrigues(R_camera_in_lframe)
    
    return {
        'position_mm': {
            'x': float(t_camera_in_lframe[0, 0]),
            'y': float(t_camera_in_lframe[1, 0]),
            'z': float(t_camera_in_lframe[2, 0])
        },
        'rotation_vector': rvec_camera.flatten().tolist(),
        'rotation_matrix': R_camera_in_lframe.tolist(),
        'distance_mm': float(np.linalg.norm(t_camera_in_lframe))
    }


def save_pose_results(results_dict: Dict[str, Any], output_file: Optional[str] = None) -> bool:
    """
    Save pose estimation results to JSON file.
    
    Args:
        results_dict: Dictionary containing all pose results
        output_file: Path to output JSON file (optional, uses config default)
        
    Returns:
        bool: True if saved successfully, False otherwise
    """
    if output_file is None:
        from config import POSE_RESULTS_FILE
        output_file = str(POSE_RESULTS_FILE)
    
    try:
        with open(output_file, 'w') as f:
            json.dump(results_dict, f, indent=2)
        print(f"✅ Results saved to {output_file}")
        return True
    except Exception as e:
        print(f"❌ Error saving results: {e}")
        return False


def load_pose_results(input_file: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Load pose estimation results from JSON file.
    
    Args:
        input_file: Path to input JSON file (optional, uses config default)
        
    Returns:
        dict: Loaded pose results or None if failed
    """
    if input_file is None:
        from config import POSE_RESULTS_FILE
        input_file = str(POSE_RESULTS_FILE)
    
    try:
        with open(input_file, 'r') as f:
            results = json.load(f)
        print(f"✅ Results loaded from {input_file}")
        return results
    except Exception as e:
        print(f"❌ Error loading results: {e}")
        return None


def validate_pose_result(result: Dict[str, Any], 
                        max_reprojection_error: float = 2.0) -> bool:
    """
    Validate a pose estimation result.
    
    Args:
        result: Pose estimation result dictionary
        max_reprojection_error: Maximum acceptable reprojection error in pixels
        
    Returns:
        bool: True if result is valid, False otherwise
    """
    if not result.get('success', False):
        return False
    
    if result.get('reprojection_error', float('inf')) > max_reprojection_error:
        return False
    
    if result.get('camera_pose_in_lframe') is None:
        return False
    
    return True


def find_nearest_point_between_lines(lines: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, float]:
    """
    Find the point that minimizes the sum of squared distances to multiple 3D lines.
    This finds the "convergence point" where all camera optical axes are closest.
    
    Args:
        lines: List of (point, direction) tuples representing 3D lines
               where point is a 3D point on the line and direction is the unit direction vector
    
    Returns:
        tuple: (convergence_point, total_distance) where convergence_point is the 3D point
               and total_distance is the sum of distances from this point to all lines
    """
    if len(lines) < 2:
        raise ValueError("Need at least 2 lines to find convergence point")
    
    # For multiple lines, we solve the least squares problem to find the point
    # that minimizes the sum of squared distances to all lines
    
    # Set up the linear system: A * p = b
    # where p is the convergence point we want to find
    A = np.zeros((3 * len(lines), 3))
    b = np.zeros(3 * len(lines))
    
    for i, (point, direction) in enumerate(lines):
        # For each line, we want to minimize ||(p - point) - ((p - point) · direction) * direction||²
        # This gives us the constraint: (I - direction * direction^T) * (p - point) = 0
        # Rearranging: (I - direction * direction^T) * p = (I - direction * direction^T) * point
        
        I = np.eye(3)
        proj_matrix = I - np.outer(direction, direction)  # Projection matrix perpendicular to line
        
        A[3*i:3*(i+1), :] = proj_matrix
        b[3*i:3*(i+1)] = proj_matrix @ point
    
    # Solve the least squares problem
    convergence_point, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
    
    # Calculate total distance from convergence point to all lines
    total_distance = 0.0
    for point, direction in lines:
        # Distance from convergence_point to line defined by (point, direction)
        to_point = convergence_point - point
        # Project onto direction and subtract to get perpendicular component
        perpendicular = to_point - np.dot(to_point, direction) * direction
        distance = np.linalg.norm(perpendicular)
        total_distance += distance
    
    return convergence_point, total_distance


def calculate_camera_convergence_point(pose_results: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Calculate the convergence point where all camera optical axes (Z-vectors) are closest.
    
    Args:
        pose_results: Dictionary of pose estimation results
        
    Returns:
        dict: Convergence point information or None if insufficient data
    """
    # Extract successful poses
    successful_poses = [(name, result) for name, result in pose_results.items() 
                       if result.get('success', False)]
    
    if len(successful_poses) < 2:
        print("⚠️ Need at least 2 successful camera poses to calculate convergence point")
        return None
    
    print(f"\n🎯 Calculating convergence point from {len(successful_poses)} camera optical axes...")
    
    # Extract camera positions and Z-vectors (optical axes)
    lines = []
    camera_info = []
    
    for image_name, result in successful_poses:
        # Get camera position
        pos = result['camera_pose_in_lframe']['position_mm']
        camera_position = np.array([pos['x'], pos['y'], pos['z']])
        
        # Get camera rotation matrix
        rotation_matrix = np.array(result['camera_pose_in_lframe']['rotation_matrix'])
        
        # Camera Z-axis (optical axis) in world coordinates
        # In camera coordinates, Z-axis points forward (into the scene)
        camera_z_local = np.array([0, 0, 1])  # Forward direction in camera coordinates
        camera_z_world = rotation_matrix @ camera_z_local
        
        # Store line (camera position + direction)
        lines.append((camera_position, camera_z_world))
        
        camera_info.append({
            'name': image_name,
            'position': camera_position,
            'z_direction': camera_z_world
        })
        
        print(f"  {image_name}: Position ({camera_position[0]:.1f}, {camera_position[1]:.1f}, {camera_position[2]:.1f})")
        print(f"    Z-vector: ({camera_z_world[0]:.3f}, {camera_z_world[1]:.3f}, {camera_z_world[2]:.3f})")
    
    # Find convergence point
    try:
        convergence_point, total_distance = find_nearest_point_between_lines(lines)
        
        # Calculate individual distances for analysis
        individual_distances = []
        for i, (point, direction) in enumerate(lines):
            to_point = convergence_point - point
            perpendicular = to_point - np.dot(to_point, direction) * direction
            distance = np.linalg.norm(perpendicular)
            individual_distances.append(distance)
            
            camera_name = camera_info[i]['name'].replace('.png', '').replace('lframe-', '')
            print(f"  Distance from {camera_name} optical axis: {distance:.2f} mm")
        
        mean_distance = total_distance / len(lines)
        
        convergence_info = {
            'point': {
                'x': float(convergence_point[0]),
                'y': float(convergence_point[1]),
                'z': float(convergence_point[2])
            },
            'total_distance': float(total_distance),
            'mean_distance': float(mean_distance),
            'individual_distances': individual_distances,
            'num_cameras': len(successful_poses),
            'camera_info': camera_info
        }
        
        print(f"\n✅ Convergence point found:")
        print(f"   Position: ({convergence_point[0]:.1f}, {convergence_point[1]:.1f}, {convergence_point[2]:.1f}) mm")
        print(f"   Mean distance to optical axes: {mean_distance:.2f} mm")
        print(f"   Total distance: {total_distance:.2f} mm")
        
        return convergence_info
        
    except Exception as e:
        print(f"❌ Error calculating convergence point: {e}")
        return None


def find_best_camera_pose(pose_results: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Find the camera pose with the lowest reprojection error.
    
    Args:
        pose_results: Dictionary of pose estimation results
        
    Returns:
        tuple: (image_name, pose_result) of best camera or None if no valid poses
    """
    successful_poses = [(name, result) for name, result in pose_results.items() 
                       if result.get('success', False)]
    
    if not successful_poses:
        return None
    
    # Find camera with lowest reprojection error
    best_camera = min(successful_poses, key=lambda x: x[1]['reprojection_error'])
    
    print(f"\n🏆 Best camera (lowest reprojection error):")
    print(f"   {best_camera[0]}: {best_camera[1]['reprojection_error']:.3f} pixels")
    
    return best_camera


def create_system_coordinate_frame(convergence_info: Dict[str, Any], 
                                  pose_results: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Create a system coordinate frame by placing the best camera's rotation matrix
    at the convergence point. This defines the local coordinate system of the camera system.
    
    Args:
        convergence_info: Convergence point information
        pose_results: Dictionary of pose estimation results
        
    Returns:
        dict: System coordinate frame information or None if failed
    """
    if convergence_info is None:
        print("⚠️ No convergence point available for system coordinate frame")
        return None
    
    # Find best camera
    best_camera = find_best_camera_pose(pose_results)
    if best_camera is None:
        print("⚠️ No valid camera poses for system coordinate frame")
        return None
    
    best_camera_name, best_pose = best_camera
    
    print(f"\n🎯 Creating system coordinate frame at convergence point...")
    print(f"   Using rotation matrix from: {best_camera_name}")
    
    # Get convergence point position
    conv_point = convergence_info['point']
    system_origin = np.array([conv_point['x'], conv_point['y'], conv_point['z']])
    
    # Get best camera's rotation matrix
    best_rotation_matrix = np.array(best_pose['camera_pose_in_lframe']['rotation_matrix'])
    
    # Create system coordinate frame
    system_frame = {
        'origin': {
            'x': float(system_origin[0]),
            'y': float(system_origin[1]),
            'z': float(system_origin[2])
        },
        'rotation_matrix': best_rotation_matrix.tolist(),
        'source_camera': best_camera_name,
        'source_reprojection_error': best_pose['reprojection_error'],
        'convergence_quality': {
            'mean_distance': convergence_info['mean_distance'],
            'total_distance': convergence_info['total_distance']
        }
    }
    
    print(f"✅ System coordinate frame created:")
    print(f"   Origin: ({system_origin[0]:.1f}, {system_origin[1]:.1f}, {system_origin[2]:.1f}) mm")
    print(f"   Based on camera: {best_camera_name} (error: {best_pose['reprojection_error']:.3f}px)")
    print(f"   Convergence quality: {convergence_info['mean_distance']:.2f}mm mean distance")
    
    return system_frame


def transform_poses_to_system_frame(pose_results: Dict[str, Any], 
                                   system_frame: Dict[str, Any]) -> Dict[str, Any]:
    """
    Transform all camera poses to the new system coordinate frame.
    
    Args:
        pose_results: Dictionary of pose estimation results
        system_frame: System coordinate frame information
        
    Returns:
        dict: Transformed pose results in system coordinates
    """
    if system_frame is None:
        print("⚠️ No system frame available for transformation")
        return pose_results
    
    print(f"\n🔄 Transforming camera poses to system coordinate frame...")
    
    # Get system frame parameters
    system_origin = np.array([
        system_frame['origin']['x'],
        system_frame['origin']['y'], 
        system_frame['origin']['z']
    ])
    system_rotation = np.array(system_frame['rotation_matrix'])
    
    # Transform each camera pose
    transformed_results = {}
    
    for image_name, result in pose_results.items():
        if not result.get('success', False):
            transformed_results[image_name] = result
            continue
        
        # Get original camera position and rotation
        orig_pos = result['camera_pose_in_lframe']['position_mm']
        camera_pos_lframe = np.array([orig_pos['x'], orig_pos['y'], orig_pos['z']])
        camera_rot_lframe = np.array(result['camera_pose_in_lframe']['rotation_matrix'])
        
        # Transform position: translate to system origin, then rotate to system frame
        pos_relative_to_system = camera_pos_lframe - system_origin
        pos_in_system_frame = system_rotation.T @ pos_relative_to_system
        
        # Transform rotation: combine rotations
        rot_in_system_frame = system_rotation.T @ camera_rot_lframe
        
        # Convert back to rotation vector for storage
        rvec_system, _ = cv2.Rodrigues(rot_in_system_frame)
        
        # Create transformed result
        transformed_result = result.copy()
        transformed_result['camera_pose_in_system_frame'] = {
            'position_mm': {
                'x': float(pos_in_system_frame[0]),
                'y': float(pos_in_system_frame[1]),
                'z': float(pos_in_system_frame[2])
            },
            'rotation_vector': rvec_system.flatten().tolist(),
            'rotation_matrix': rot_in_system_frame.tolist(),
            'distance_mm': float(np.linalg.norm(pos_in_system_frame))
        }
        
        transformed_results[image_name] = transformed_result
        
        camera_name = image_name.replace('.png', '').replace('lframe-', '')
        print(f"   {camera_name}: ({pos_in_system_frame[0]:6.1f}, {pos_in_system_frame[1]:6.1f}, {pos_in_system_frame[2]:6.1f}) mm")
    
    print(f"✅ Transformed {len([r for r in transformed_results.values() if r.get('success', False)])} camera poses to system frame")
    
    return transformed_results


def print_pose_summary(pose_results: Dict[str, Any]) -> None:
    """
    Print a formatted summary of pose estimation results.
    
    Args:
        pose_results: Dictionary of pose estimation results
    """
    print(f"\n📊 POSE ESTIMATION SUMMARY:")
    print(f"{'='*80}")
    print(f"{'Image':25} | {'Position (X, Y, Z)':25} | {'Distance':10} | {'Error':8}")
    print(f"{'-'*80}")
    
    for img_name, result in pose_results.items():
        if result.get('success', False):
            pos = result['camera_pose_in_lframe']['position_mm']
            dist = result['camera_pose_in_lframe']['distance_mm']
            error = result['reprojection_error']
            print(f"{img_name:25} | ({pos['x']:6.1f}, {pos['y']:6.1f}, {pos['z']:6.1f}) | "
                  f"{dist:7.1f}mm | {error:6.2f}px")
        else:
            print(f"{img_name:25} | {'FAILED':25} | {'N/A':10} | {'N/A':8}")
