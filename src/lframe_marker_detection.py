import cv2
import numpy as np

def detect_lframe_markers(image_path, visualize=True):
    """
    Detect L-frame markers in an image and return their centers.
    
    This function extracts circular markers from L-frame images using OpenCV's
    HoughCircles detection. It filters and orders the detected circles to
    identify the most likely L-frame markers.
    
    Args:
        image_path (str): Path to the image file
        visualize (bool): Whether to display detection results
        
    Returns:
        tuple: (image_points, image) where:
            - image_points: numpy array of shape (N, 2) with marker centers in pixels
            - image: OpenCV image with detected markers drawn (if visualize=True)
            
    Raises:
        ValueError: If image cannot be loaded
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
        
    # Convert to grayscale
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
        # Look for circles with reasonable radius (8-20 pixels for 8mm markers)
        filtered_circles = []
        for (x, y, r) in circles:
            if 8 <= r <= 20:  # Reasonable size for 8mm markers
                filtered_circles.append((x, y, r))
        
        if len(filtered_circles) >= 3:
            # Order markers based on L-frame geometry
            selected_circles = _order_markers_for_lframe(filtered_circles)
            circles = np.array(selected_circles)
            
            # Extract just the center coordinates
            image_points = circles[:, :2].astype(np.float32)
            
            print(f"Detected {len(image_points)} L-frame markers:")
            for i, (x, y) in enumerate(image_points):
                print(f"  Marker {i}: ({x:.1f}, {y:.1f}) pixels")
        else:
            print(f"Found {len(filtered_circles)} suitable markers, need at least 3")
            if len(filtered_circles) > 0:
                circles = np.array(filtered_circles)
                image_points = circles[:, :2].astype(np.float32)
        
        if visualize and image_points is not None:
            # Draw detected circles
            for i, (x, y, r) in enumerate(circles):
                cv2.circle(image, (x, y), r, (0, 255, 0), 2)
                cv2.circle(image, (x, y), 2, (0, 0, 255), 3)
                cv2.putText(image, str(i), (x-10, y-10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            cv2.imshow("Detected Markers", image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        print("No circles detected!")
        
    return image_points, image

def _order_markers_for_lframe(circles):
    """
    Order detected circles to match L-frame geometry using actual 3D distances.
    L-frame has: corner (0,0,0), long leg end (100,0,0), short leg end (0,60,0), middle marker (35,0,0)
    
    Args:
        circles: List of (x, y, r) tuples representing detected circles
        
    Returns:
        List of ordered circles corresponding to [corner, long_leg_end, short_leg_end, middle_marker]
    """
    if len(circles) < 3:
        return circles
    
    # Convert to numpy array for easier manipulation
    circles = np.array(circles)
    centers = circles[:, :2]
    
    # Expected 3D geometry (in mm)
    expected_3d = np.array([
        [0.0, 0.0, 0.0],    # Corner
        [100.0, 0.0, 0.0],  # Long leg end
        [0.0, 60.0, 0.0],   # Short leg end
        [35.0, 0.0, 0.0]    # Middle marker
    ])
    
    # Expected 2D distances between markers (in 3D space)
    expected_distances = {
        (0, 1): 100.0,  # Corner to long leg end
        (0, 2): 60.0,   # Corner to short leg end
        (0, 3): 35.0,   # Corner to middle marker
        (1, 2): np.sqrt(100**2 + 60**2),  # Long leg to short leg (hypotenuse)
        (1, 3): 65.0,   # Long leg end to middle marker
        (2, 3): np.sqrt(35**2 + 60**2)    # Short leg to middle marker
    }
    
    n_circles = len(circles)
    best_assignment = None
    best_score = float('inf')
    
    # Try all possible assignments of circles to markers
    from itertools import permutations
    
    for perm in permutations(range(n_circles), min(4, n_circles)):
        if len(perm) < 3:
            continue
            
        # Calculate score based on how well the distances match expected geometry
        score = 0
        valid_assignment = True
        
        for i in range(len(perm)):
            for j in range(i + 1, len(perm)):
                if (i, j) in expected_distances:
                    # Calculate actual pixel distance
                    actual_dist = np.linalg.norm(centers[perm[i]] - centers[perm[j]])
                    expected_dist = expected_distances[(i, j)]
                    
                    # We don't know the scale, so we'll use relative distances
                    # The score is based on how well the ratios match
                    if i == 0 and j == 1:  # Corner to long leg (reference distance)
                        scale_factor = actual_dist / expected_dist
                        reference_dist = actual_dist
                    elif i == 0:  # Other distances from corner
                        expected_scaled = expected_dist * scale_factor if 'scale_factor' in locals() else expected_dist
                        error = abs(actual_dist - expected_scaled) / expected_scaled
                        score += error
                        
                        # If error is too large, this assignment is invalid
                        if error > 0.3:  # 30% tolerance
                            valid_assignment = False
                            break
            
            if not valid_assignment:
                break
        
        if valid_assignment and score < best_score:
            best_score = score
            best_assignment = perm
    
    if best_assignment is not None:
        # Return circles in the correct order
        ordered_circles = [circles[i] for i in best_assignment]
        return ordered_circles
    else:
        # Fallback: use simple geometric ordering
        return _simple_geometric_ordering(circles)

def _simple_geometric_ordering(circles):
    """
    Fallback function for ordering markers using simple geometric heuristics.
    """
    circles = np.array(circles)
    centers = circles[:, :2]
    
    # Find corner as the marker that minimizes the sum of distances to all other markers
    # (corner should be central to the L-shape)
    total_distances = []
    for i, center in enumerate(centers):
        total_dist = np.sum([np.linalg.norm(center - other) for j, other in enumerate(centers) if i != j])
        total_distances.append(total_dist)
    
    corner_idx = np.argmin(total_distances)
    corner = centers[corner_idx]
    
    # Find the two markers that are furthest from each other (likely long leg end and short leg end)
    max_dist = 0
    leg_end_indices = []
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            if i != corner_idx and j != corner_idx:
                dist = np.linalg.norm(centers[i] - centers[j])
                if dist > max_dist:
                    max_dist = dist
                    leg_end_indices = [i, j]
    
    # Determine which is long leg end and which is short leg end based on distance from corner
    if len(leg_end_indices) == 2:
        dist1 = np.linalg.norm(centers[leg_end_indices[0]] - corner)
        dist2 = np.linalg.norm(centers[leg_end_indices[1]] - corner)
        
        # Longer distance from corner should be the long leg end (100mm vs 60mm)
        if dist1 > dist2:
            long_leg_idx, short_leg_idx = leg_end_indices[0], leg_end_indices[1]
        else:
            long_leg_idx, short_leg_idx = leg_end_indices[1], leg_end_indices[0]
    else:
        # Fallback if we can't find two leg ends
        remaining = [i for i in range(len(centers)) if i != corner_idx]
        long_leg_idx = remaining[0] if len(remaining) > 0 else corner_idx
        short_leg_idx = remaining[1] if len(remaining) > 1 else corner_idx
    
    # Find middle marker (if exists) - should be between corner and long leg end
    middle_idx = None
    if len(circles) >= 4:
        remaining_indices = [i for i in range(len(circles)) if i not in [corner_idx, long_leg_idx, short_leg_idx]]
        if remaining_indices:
            middle_idx = remaining_indices[0]
    
    # Return in order: corner, long leg end, short leg end, middle marker (if exists)
    ordered_indices = [corner_idx, long_leg_idx, short_leg_idx]
    if middle_idx is not None:
        ordered_indices.append(middle_idx)
    
    return [circles[i] for i in ordered_indices]

# Example usage
if __name__ == "__main__":
    # Test on all L-frame images
    import os
    
    image_dir = "/Users/charlie/Documents/cali-data/src/images"
    image_files = [f for f in os.listdir(image_dir) if f.endswith('.png')]
    
    for image_file in sorted(image_files):
        print(f"\n{'='*50}")
        print(f"Processing: {image_file}")
        print(f"{'='*50}")
        
        image_path = os.path.join(image_dir, image_file)
        
        try:
            image_points, image = detect_lframe_markers(image_path, visualize=True)
            
            if image_points is not None:
                print(f"Successfully detected {len(image_points)} markers")
            else:
                print("No markers detected")
                
        except Exception as e:
            print(f"Error processing {image_file}: {e}")
