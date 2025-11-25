import cv2
import numpy as np

def draw_lframe_coordinate_system(image, image_points, camera_matrix, dist_coeffs, 
                                 rvec=None, tvec=None, scale=50):
    """
    Draw the L-frame coordinate system axes on the image.
    
    Args:
        image: OpenCV image
        image_points: Detected marker centers (N, 2) array
        camera_matrix: Camera intrinsic matrix (3, 3)
        dist_coeffs: Camera distortion coefficients
        rvec: Rotation vector of L-frame in camera coordinates (optional)
        tvec: Translation vector of L-frame in camera coordinates (optional)
        scale: Length of axes in mm (default: 50mm)
        
    Returns:
        image: Image with coordinate system drawn
    """
    if rvec is None or tvec is None:
        # If no pose provided, estimate a simple coordinate system
        # based on the detected markers
        return _draw_estimated_coordinate_system(image, image_points, scale)
    
    # Define L-frame coordinate system axes in 3D (in mm)
    # Origin at corner, X along long leg (100mm), Y along short leg (60mm), Z pointing out
    axis_points = np.array([
        [0, 0, 0],           # Origin
        [scale, 0, 0],       # X-axis (red)
        [0, scale, 0],       # Y-axis (green) 
        [0, 0, scale]        # Z-axis (blue)
    ], dtype=np.float32)
    
    # Project 3D axes points to 2D image coordinates
    projected_points, _ = cv2.projectPoints(
        axis_points, rvec, tvec, camera_matrix, dist_coeffs
    )
    projected_points = projected_points.reshape(-1, 2).astype(int)
    
    # Draw axes
    origin = tuple(projected_points[0])
    
    # X-axis (red) - along long leg
    cv2.arrowedLine(image, origin, tuple(projected_points[1]), (0, 0, 255), 3)
    cv2.putText(image, 'X', tuple(projected_points[1]), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # Y-axis (green) - along short leg
    cv2.arrowedLine(image, origin, tuple(projected_points[2]), (0, 255, 0), 3)
    cv2.putText(image, 'Y', tuple(projected_points[2]), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Z-axis (blue) - pointing out of plane
    cv2.arrowedLine(image, origin, tuple(projected_points[3]), (255, 0, 0), 3)
    cv2.putText(image, 'Z', tuple(projected_points[3]), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    return image

def _draw_estimated_coordinate_system(image, image_points, scale=50):
    """
    Draw an estimated coordinate system based on detected markers.
    This is used when we don't have the full pose information.
    
    Args:
        image: OpenCV image
        image_points: Detected marker centers (N, 2) array
        scale: Scale factor for axis length
        
    Returns:
        image: Image with estimated coordinate system drawn
    """
    if len(image_points) < 3:
        return image
    
    # Assume first marker is the corner (origin)
    origin = tuple(image_points[0].astype(int))
    
    # Estimate X-axis direction (long leg) - from origin to furthest marker
    distances = np.linalg.norm(image_points - image_points[0], axis=1)
    x_end_idx = np.argmax(distances[1:]) + 1  # Exclude origin
    x_end = tuple(image_points[x_end_idx].astype(int))
    
    # Estimate Y-axis direction (short leg) - perpendicular to X
    x_vector = image_points[x_end_idx] - image_points[0]
    x_vector = x_vector / np.linalg.norm(x_vector)
    
    # Find marker that's most perpendicular to X-axis
    y_candidates = []
    for i, point in enumerate(image_points[1:], 1):
        if i != x_end_idx:
            vector = point - image_points[0]
            vector = vector / np.linalg.norm(vector)
            # Calculate perpendicular component
            perp_component = np.abs(np.cross(x_vector, vector))
            y_candidates.append((i, perp_component))
    
    if y_candidates:
        y_end_idx = max(y_candidates, key=lambda x: x[1])[0]
        y_end = tuple(image_points[y_end_idx].astype(int))
    else:
        # Fallback: create perpendicular vector
        perp_vector = np.array([-x_vector[1], x_vector[0]])
        y_end = tuple((image_points[0] + perp_vector * scale).astype(int))
    
    # Draw coordinate system
    # X-axis (red) - long leg
    cv2.arrowedLine(image, origin, x_end, (0, 0, 255), 3)
    cv2.putText(image, 'X', x_end, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # Y-axis (green) - short leg  
    cv2.arrowedLine(image, origin, y_end, (0, 255, 0), 3)
    cv2.putText(image, 'Y', y_end, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Z-axis (blue) - pointing out (estimated direction)
    # For 2D image, Z-axis should point "out of the plane" 
    # We'll estimate this as perpendicular to both X and Y in 3D space
    y_vector = image_points[y_end_idx] - image_points[0]
    y_vector = y_vector / np.linalg.norm(y_vector)
    
    # Create a 3D cross product: Z = X × Y
    # Since we're in 2D, we need to determine the correct direction for Z
    # The Z-axis should point "up" (toward camera when L-frame is flat)
    # We'll use the cross product of X and Y vectors in 3D space
    
    # Convert 2D vectors to 3D (add z=0 component)
    x_3d = np.array([x_vector[0], x_vector[1], 0])
    y_3d = np.array([y_vector[0], y_vector[1], 0])
    
    # Calculate 3D cross product: Z = X × Y
    z_3d = np.cross(x_3d, y_3d)
    
    # The Z component should be negative (pointing away from camera)
    # If it's positive, flip the direction
    if z_3d[2] > 0:
        z_3d = -z_3d
    
    # Project back to 2D for drawing (use the direction, not the magnitude)
    z_vector_2d = z_3d[:2] / np.linalg.norm(z_3d[:2]) if np.linalg.norm(z_3d[:2]) > 0 else np.array([0, 1])
    
    # In image coordinates, Y=0 is at top, Y increases downward
    # So for Z to point "up" in the image, it needs negative Y component
    if z_vector_2d[1] > 0:
        z_vector_2d = -z_vector_2d
    z_end = tuple((image_points[0] + z_vector_2d * scale).astype(int))
    cv2.arrowedLine(image, origin, z_end, (255, 0, 0), 3)
    cv2.putText(image, 'Z', z_end, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    return image

def draw_lframe_dimensions(image, image_points):
    """
    Draw the L-frame dimensions on the image.
    
    Args:
        image: OpenCV image
        image_points: Detected marker centers (N, 2) array
        
    Returns:
        image: Image with dimensions drawn
    """
    if len(image_points) < 4:
        return image
    
    # Draw L-frame outline
    # Long leg (100mm)
    cv2.line(image, 
             tuple(image_points[0].astype(int)), 
             tuple(image_points[1].astype(int)), 
             (255, 255, 0), 2)  # Yellow
    
    # Short leg (60mm)
    cv2.line(image, 
             tuple(image_points[0].astype(int)), 
             tuple(image_points[2].astype(int)), 
             (255, 255, 0), 2)  # Yellow
    
    # Far corner connection (if 4th marker exists)
    if len(image_points) >= 4:
        cv2.line(image, 
                 tuple(image_points[1].astype(int)), 
                 tuple(image_points[3].astype(int)), 
                 (255, 255, 0), 2)  # Yellow
        cv2.line(image, 
                 tuple(image_points[2].astype(int)), 
                 tuple(image_points[3].astype(int)), 
                 (255, 255, 0), 2)  # Yellow
    
    # Add dimension labels
    # Long leg dimension
    mid_long = (image_points[0] + image_points[1]) / 2
    cv2.putText(image, '100mm', 
               tuple(mid_long.astype(int)), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    # Short leg dimension
    mid_short = (image_points[0] + image_points[2]) / 2
    cv2.putText(image, '60mm', 
               tuple(mid_short.astype(int)), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    return image

# Example usage
if __name__ == "__main__":
    # Test the coordinate system drawing
    import os
    from lframe_marker_detection import detect_lframe_markers
    
    image_dir = "/Users/charlie/Documents/cali-data/src/images"
    image_files = [f for f in os.listdir(image_dir) if f.endswith('.png')]
    
    for image_file in sorted(image_files):
        print(f"\nProcessing: {image_file}")
        
        image_path = os.path.join(image_dir, image_file)
        
        try:
            # Detect markers
            image_points, image = detect_lframe_markers(image_path, visualize=False)
            
            if image_points is not None and len(image_points) >= 3:
                # Draw coordinate system
                image_with_coords = draw_lframe_coordinate_system(image.copy(), image_points, None, None)
                
                # Draw dimensions
                image_with_dims = draw_lframe_dimensions(image_with_coords, image_points)
                
                # Display result
                cv2.imshow(f"L-Frame Coordinate System: {image_file}", image_with_dims)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
                
            else:
                print(f"Insufficient markers detected in {image_file}")
                
        except Exception as e:
            print(f"Error processing {image_file}: {e}")
