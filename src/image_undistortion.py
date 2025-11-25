import cv2
import numpy as np
import json

def load_camera_parameters(calibration_file):
    """
    Load camera calibration parameters from JSON file.
    
    Args:
        calibration_file: Path to camera_parameters.json file
        
    Returns:
        tuple: (camera_matrix, dist_coeffs) as numpy arrays
    """
    with open(calibration_file, 'r') as f:
        calib_data = json.load(f)
    
    camera_matrix = np.array(calib_data['camera_matrix'], dtype=np.float32)
    dist_coeffs = np.array(calib_data['dist_coeffs'], dtype=np.float32)
    
    return camera_matrix, dist_coeffs

def undistort_image(image, camera_matrix, dist_coeffs):
    """
    Undistort an image using camera calibration parameters.
    
    Args:
        image: Input image (OpenCV format)
        camera_matrix: Camera intrinsic matrix (3, 3)
        dist_coeffs: Camera distortion coefficients
        
    Returns:
        undistorted_image: Undistorted image
    """
    undistorted = cv2.undistort(image, camera_matrix, dist_coeffs)
    return undistorted

def undistort_points(points, camera_matrix, dist_coeffs):
    """
    Undistort 2D points using camera calibration parameters.
    
    Args:
        points: Array of 2D points (N, 2)
        camera_matrix: Camera intrinsic matrix (3, 3)
        dist_coeffs: Camera distortion coefficients
        
    Returns:
        undistorted_points: Undistorted 2D points (N, 2)
    """
    if points is None or len(points) == 0:
        return points
    
    # Reshape points for cv2.undistortPoints
    points_reshaped = points.reshape(-1, 1, 2).astype(np.float32)
    
    # Undistort points
    undistorted_points = cv2.undistortPoints(points_reshaped, camera_matrix, dist_coeffs)
    
    # Reshape back to (N, 2)
    undistorted_points = undistorted_points.reshape(-1, 2)
    
    return undistorted_points

# Example usage
if __name__ == "__main__":
    # Test undistortion
    calibration_file = "/Users/charlie/Documents/cali-data/calibration/mono_results/camera_parameters.json"
    
    # Load camera parameters
    camera_matrix, dist_coeffs = load_camera_parameters(calibration_file)
    
    print("Camera matrix:")
    print(camera_matrix)
    print("\nDistortion coefficients:")
    print(dist_coeffs)
    
    # Test with a sample image
    import os
    image_dir = "/Users/charlie/Documents/cali-data/src/images"
    image_files = [f for f in os.listdir(image_dir) if f.endswith('.png')]
    
    if image_files:
        image_path = os.path.join(image_dir, image_files[0])
        image = cv2.imread(image_path)
        
        if image is not None:
            # Undistort image
            undistorted = undistort_image(image, camera_matrix, dist_coeffs)
            
            # Show comparison
            cv2.imshow("Original", image)
            cv2.imshow("Undistorted", undistorted)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            print(f"Successfully undistorted {image_files[0]}")
        else:
            print("Could not load test image")
    else:
        print("No test images found")
