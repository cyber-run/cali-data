"""
Stereo Camera Calibration Visualization Module

This module contains all the visualization logic for stereo camera calibration, including:
- 3D visualization of camera frustums and checkerboards
- Reprojection error bar charts
- Depth resolution plots
- Quality metrics visualization

All visualizations are consolidated into a single Plotly figure with subplots, using a dark theme.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
import colorsys
from pathlib import Path
import cv2
# Import triangulate_checkerboards from the calibration module
try:
    from .stereo_calibration import triangulate_checkerboards, create_checkerboard_rectangle
except ImportError:
    from stereo_calibration import triangulate_checkerboards, create_checkerboard_rectangle
import logging

# Configure logger for this module
logger = logging.getLogger(__name__)

def generate_distinct_colors(n):
    """
    Generate n visually distinct colors.
    
    Args:
        n: Number of colors to generate
        
    Returns:
        list: List of RGB color strings
    """
    colors = []
    for i in range(n):
        # Use HSV color space for even distribution
        h = i / n
        s = 0.8
        v = 0.9
        # Convert to RGB
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        # Convert to 0-255 range and create color string
        color = f'rgb({int(r*255)}, {int(g*255)}, {int(b*255)})'
        colors.append(color)
    
    return colors

def create_camera_frustum_traces_and_layout(K, R, T, image_size=(720, 540), frustum_scale=100, color='blue', name_prefix=''):
    """
    Create camera frustum traces and layout for visualization.
    
    Args:
        K: Camera intrinsic matrix
        R: Rotation matrix
        T: Translation vector
        image_size: Image size (width, height)
        frustum_scale: Scale factor for visualization
        color: Color of the frustum
        name_prefix: Prefix for trace names (e.g., 'Left ', 'Right ')
        
    Returns:
        tuple: (list of traces, list of frustum vertices)
    """
    # Camera center
    C = -np.linalg.inv(R) @ T
    
    # Principal point and focal length
    cx, cy = K[0, 2], K[1, 2]
    fx, fy = K[0, 0], K[1, 1]
    
    # Image corners in normalized coordinates
    width, height = image_size
    corners = np.array([
        [0, 0],          # Top-left
        [width, 0],      # Top-right
        [width, height], # Bottom-right
        [0, height]      # Bottom-left
    ])
    
    # Convert to camera coordinates
    corners_norm = np.zeros((4, 3))
    for i, (x, y) in enumerate(corners):
        # Normalized coordinates
        corners_norm[i, 0] = (x - cx) / fx
        corners_norm[i, 1] = (y - cy) / fy
        corners_norm[i, 2] = 1.0
    
    # Scale for visualization
    corners_norm *= frustum_scale
    
    # Transform to world coordinates
    corners_world = np.zeros((4, 3))
    for i in range(4):
        corners_world[i] = (R.T @ corners_norm[i]) + C.flatten()
    
    # Create frustum vertices
    vertices = np.vstack([C.flatten(), corners_world])
    
    # Create frustum faces (triangles)
    # Base vertices are corners_world, which are vertices[1] through vertices[4]
    faces = [
        [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1],  # Side faces
        [1, 2, 3], [1, 3, 4]  # Base face (split into two triangles)
    ]
    
    frustum_trace = go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=[face[0] for face in faces],
        j=[face[1] for face in faces],
        k=[face[2] for face in faces],
        opacity=0.5, # Reduced opacity for subplots
        color=color,
        name=f'{name_prefix}Camera Frustum',
        showlegend=False # Disabled for consolidated plot
    )
    
    return [frustum_trace], vertices

def plot_camera_frustums_with_checkerboards_traces_and_layout(calib_data, checkerboard_positions, image_size=(720,540)):
    """
    Create traces and layout for 3D plot of camera frustums and checkerboard positions.
    
    Args:
        calib_data: Calibration data dictionary
        checkerboard_positions: List of 3D checkerboard positions
        image_size: Tuple (width, height) of the camera image resolution
        
    Returns:
        tuple: (list of traces, dict for scene layout)
    """
    traces = []
    
    # Extract calibration data
    left_K = calib_data['left_K']
    right_K = calib_data['right_K']
    R_stereo = calib_data['R'] # Rotation from left to right camera
    T_stereo = calib_data['T'] # Translation from left to right camera
    
    # Create camera frustums (with reduced scale for subplots)
    # Left camera is at origin, aligned with world axes
    left_frustum_traces, left_frustum_vertices = create_camera_frustum_traces_and_layout(
        left_K, np.eye(3), np.zeros((3,1)), image_size=image_size, frustum_scale=75, color='rgb(65, 105, 225)', name_prefix='Left '
    )
    traces.extend(left_frustum_traces)
    
    # Right camera is transformed relative to the left
    right_frustum_traces, right_frustum_vertices = create_camera_frustum_traces_and_layout(
        right_K, R_stereo, T_stereo, image_size=image_size, frustum_scale=75, color='rgb(220, 20, 60)', name_prefix='Right '
    )
    traces.extend(right_frustum_traces)
    
    # Generate distinct colors for checkerboards
    num_checkerboards = len(checkerboard_positions)
    checkerboard_colors = generate_distinct_colors(num_checkerboards)
    
    all_points_for_bounds = []
    all_points_for_bounds.extend(left_frustum_vertices)
    all_points_for_bounds.extend(right_frustum_vertices)

    # Add checkerboards as rectangles
    for i, checkerboard in enumerate(checkerboard_positions):
        corners = checkerboard['corners']
        all_points_for_bounds.extend(corners)
        
        # Add checkerboard as a mesh (two triangles for a rectangle)
        traces.append(go.Mesh3d(
            x=corners[:, 0], y=corners[:, 1], z=corners[:, 2],
            i=[0, 0], j=[1, 2], k=[2, 3], # Defines two triangles (0,1,2) and (0,2,3)
            opacity=0.6, color=checkerboard_colors[i], showlegend=False
        ))
        # Add a small scatter point at the center of each checkerboard for legend
        center = np.mean(corners, axis=0)
        traces.append(go.Scatter3d(
            x=[center[0]], y=[center[1]], z=[center[2]],
            mode='markers', marker=dict(color=checkerboard_colors[i], size=3),
            name=f'Board {i+1}', showlegend=False # Disabled
        ))

    # Add coordinate axes (shorter for subplots)
    axis_length = max(30, np.linalg.norm(T_stereo) / 3) if T_stereo is not None else 30
    origin = np.zeros(3)
    
    traces.append(go.Scatter3d(
        x=[origin[0], origin[0] + axis_length], y=[origin[1], origin[1]], z=[origin[2], origin[2]],
        mode='lines', line=dict(color='red', width=3), name='X-axis', showlegend=False # Disabled
    ))
    traces.append(go.Scatter3d(
        x=[origin[0], origin[0]], y=[origin[1], origin[1] + axis_length], z=[origin[2], origin[2]],
        mode='lines', line=dict(color='green', width=3), name='Y-axis', showlegend=False # Disabled
    ))
    traces.append(go.Scatter3d(
        x=[origin[0], origin[0]], y=[origin[1], origin[1]], z=[origin[2], origin[2] + axis_length],
        mode='lines', line=dict(color='blue', width=3), name='Z-axis', showlegend=False # Disabled
    ))
    
    # Add baseline
    if T_stereo is not None:
        baseline_val = np.linalg.norm(T_stereo)
        right_cam_center_world = right_frustum_vertices[0,:]

        traces.append(go.Scatter3d(
            x=[left_frustum_vertices[0,0], right_cam_center_world[0]], # From left cam center to right cam center
            y=[left_frustum_vertices[0,1], right_cam_center_world[1]],
            z=[left_frustum_vertices[0,2], right_cam_center_world[2]],
            mode='lines', line=dict(color='yellow', width=4, dash='dash'),
            name=f'Baseline: {baseline_val:.2f} mm', showlegend=False # Disabled
        ))

    # Calculate ranges for scene axes
    scene_layout = {
        'xaxis': {'title_text': "X (mm)", 'gridcolor': "rgb(50,50,50)", 'zerolinecolor': "rgb(50,50,50)"},
        'yaxis': {'title_text': "Y (mm)", 'gridcolor': "rgb(50,50,50)", 'zerolinecolor': "rgb(50,50,50)"},
        'zaxis': {'title_text': "Z (mm)", 'gridcolor': "rgb(50,50,50)", 'zerolinecolor': "rgb(50,50,50)"},
        'aspectmode': 'data', 
        'camera': dict(up=dict(x=0,y=-1,z=0), center=dict(x=0,y=0,z=0), eye=dict(x=-0.5, y=-0.5, z=-2.5)) # Adjusted eye position
    }
    if all_points_for_bounds:
        all_points_np = np.array(all_points_for_bounds)
        x_min, x_max = np.min(all_points_np[:, 0]), np.max(all_points_np[:, 0])
        y_min, y_max = np.min(all_points_np[:, 1]), np.max(all_points_np[:, 1])
        z_min, z_max = np.min(all_points_np[:, 2]), np.max(all_points_np[:, 2])
        
        padding = max(50, baseline_val * 0.2 if T_stereo is not None else 50) # Dynamic padding
        scene_layout['xaxis']['range'] = [x_min - padding, x_max + padding]
        scene_layout['yaxis']['range'] = [y_min - padding, y_max + padding]
        scene_layout['zaxis']['range'] = [z_min - padding, z_max + padding]
    
    return traces, scene_layout

def plot_reprojection_errors_traces_and_layout(error_data):
    """
    Create traces and layout for bar chart of reprojection errors.
    
    Args:
        error_data: Dictionary containing reprojection errors
        
    Returns:
        tuple: (list of traces, dict for xaxis layout, dict for yaxis layout)
    """
    traces = []
    errors = error_data.get('reprojection_errors', [])
    mean_error = error_data.get('mean_error', 0)
    
    indices = list(range(len(errors)))
    
    traces.append(go.Bar(
        x=indices, y=errors,
        marker=dict(color='rgba(65, 105, 225, 0.7)', line=dict(color='rgba(65, 105, 225, 1.0)', width=1)),
        name='Reprojection Error', showlegend=False
    ))
    
    xaxis_layout = {'title_text': 'Image Pair Index', 'gridcolor':'rgb(50,50,50)', 'zerolinecolor':'rgb(50,50,50)'}
    yaxis_layout = {'title_text': 'Reprojection Error (pixels)', 'gridcolor':'rgb(50,50,50)', 'zerolinecolor':'rgb(50,50,50)'}
    
    return traces, xaxis_layout, yaxis_layout

def plot_depth_resolution_traces_and_layout(quality_metrics):
    """
    Create traces and layout for plot of depth resolution.
    
    Args:
        quality_metrics: Dictionary containing quality metrics
        
    Returns:
        tuple: (list of traces, dict for xaxis layout, dict for yaxis layout)
    """
    traces = []
    distances = []
    resolutions = []
    
    for key, value in quality_metrics.items():
        if key.startswith('depth_resolution_at_'):
            try:
                distance = int(key.split('_')[-1].replace('mm', ''))
                distances.append(distance)
                resolutions.append(value)
            except ValueError:
                logger.warning(f"Could not parse distance from quality metric key: {key}")

    if distances and resolutions:
        sorted_indices = np.argsort(distances)
        distances = [distances[i] for i in sorted_indices]
        resolutions = [resolutions[i] for i in sorted_indices]
        
        traces.append(go.Scatter(
            x=distances, y=resolutions, mode='lines+markers',
            line=dict(color='rgba(65, 105, 225, 1.0)', width=2), marker=dict(size=8),
            name='Depth Resolution', showlegend=False
        ))
    
    xaxis_layout = {'title_text': 'Distance (mm)', 'gridcolor':'rgb(50,50,50)', 'zerolinecolor':'rgb(50,50,50)'}
    yaxis_layout = {'title_text': 'Depth Resolution (mm)', 'gridcolor':'rgb(50,50,50)', 'zerolinecolor':'rgb(50,50,50)'}
    
    return traces, xaxis_layout, yaxis_layout

def plot_quality_metrics_radar_traces_and_layout(quality_metrics):
    """
    Create traces and layout for radar chart of quality metrics.
    
    Args:
        quality_metrics: Dictionary containing quality metrics
        
    Returns:
        tuple: (list of traces, dict for polar layout)
    """
    traces = []
    # Select metrics for radar chart
    # (label, max_val, is_lower_better)
    metric_definitions = {
        'corner_detection_rate': ('Corner Detect Rate', 1.0, False),
        'roi_overlap_percentage': ('ROI Overlap %', 100.0, False),
        'overall_quality_score': ('Overall Quality', 1.0, False),
        'stereo_calibration_error': ('Calib Error (px)', 1.0, True), # Target < 1px
        'mean_epipolar_deviation': ('Epipolar Align (px)', 1.0, True) # Target < 1px
    }
    
    theta = [] # Labels for radar axes
    r_values = [] # Normalized values for radar
    
    for key, (label, max_val, lower_is_better) in metric_definitions.items():
        if key in quality_metrics:
            theta.append(label)
            value = quality_metrics[key]
            if lower_is_better:
                # Normalize so 0 is best (at max_val or higher), 1 is worst (at 0 value)
                # Or better: 1 is best (at 0 error), 0 is worst (at max_val error)
                normalized_value = max(0, 1.0 - (value / max_val))
            else:
                normalized_value = value / max_val
            r_values.append(min(1.0, max(0, normalized_value))) # Ensure strictly 0-1

    if theta and r_values:
        traces.append(go.Scatterpolar(
            r=r_values, theta=theta, fill='toself',
            fillcolor='rgba(65, 105, 225, 0.5)',
            line=dict(color='rgba(65, 105, 225, 1.0)', width=2),
            name='Quality Metrics', showlegend=False
        ))
    
    polar_layout = dict(
        radialaxis=dict(visible=True, range=[0, 1], gridcolor='rgb(50,50,50)'),
        angularaxis=dict(gridcolor='rgb(50,50,50)'),
        bgcolor='rgb(30,30,30)'
    )
    
    return traces, polar_layout

def visualize_calibration_results(calibration_dir):
    """
    Visualize all calibration results in a single figure with subplots 
    and save it as an interactive HTML file and a static image.
    
    Args:
        calibration_dir (str): Directory containing calibration data
        
    Returns:
        plotly.graph_objects.Figure or None: Consolidated plot figure, or None on failure.
    """
    logger.info(f"Visualizing consolidated calibration results from {calibration_dir}...")
    
    all_calib_data = load_calibration_data(calibration_dir)
    if not all_calib_data:
        logger.error("Failed to load main calibration data. Skipping all visualizations.")
        return None

    # Prepare checkerboard positions for the 3D plot
    checkerboard_positions_for_plot = []
    try:
        corner_data_path = os.path.join(calibration_dir, "corner_data.json")
        if os.path.exists(corner_data_path):
            with open(corner_data_path, 'r') as f:
                corner_data = json.load(f)
            
            required_calib_keys = ['left_K', 'right_K', 'R', 'T']
            required_corner_keys = ['object_points', 'left_corners', 'right_corners', 'checkerboard_size', 'square_size']

            if not all(key in all_calib_data for key in required_calib_keys):
                logger.warning("Missing some camera/stereo parameters. Cannot triangulate for 3D plot.")
            elif not all(key in corner_data for key in required_corner_keys):
                logger.warning("Missing required keys in corner_data.json. Skipping 3D checkerboard plot.")
            elif not corner_data['object_points']:
                 logger.warning("object_points list is empty in corner_data.json. Skipping 3D checkerboard plot.")
            else:
                object_points_np = [np.array(op) for op in corner_data['object_points']]
                left_corners_np = [np.array(lc) for lc in corner_data['left_corners']]
                right_corners_np = [np.array(rc) for rc in corner_data['right_corners']]
                cs_config = tuple(corner_data['checkerboard_size'])
                sq_config = float(corner_data['square_size'])
                
                # Assuming image size is needed for frustum, try to get from P1 or K matrix if available
                # This is a placeholder, ideally image size should be explicitly saved or passed
                img_width, img_height = 1280, 720 # Default placeholder
                if 'P1' in all_calib_data: # P = K[R|t], K has cx, cy
                    # cx = P1[0,2], cy = P1[1,2]. Typically img_width is around 2*cx.
                    img_width = int(all_calib_data['P1'][0,2] * 2)
                    img_height = int(all_calib_data['P1'][1,2] * 2)
                elif 'left_K' in all_calib_data:
                    img_width = int(all_calib_data['left_K'][0,2] * 2)
                    img_height = int(all_calib_data['left_K'][1,2] * 2)
                logger.info(f"Using image size for frustum: ({img_width}, {img_height})")

                logger.info("Attempting to triangulate checkerboards for 3D plot...")
                checkerboard_positions_for_plot = triangulate_checkerboards(
                    object_points_np, left_corners_np, right_corners_np,
                    all_calib_data, checkerboard_size=cs_config, square_size=sq_config
                )
                if checkerboard_positions_for_plot:
                    logger.info(f"Successfully triangulated {len(checkerboard_positions_for_plot)} checkerboard positions.")
                else:
                    logger.warning("Triangulation resulted in no checkerboard positions for 3D plot.")
        else:
            logger.warning(f"{corner_data_path} not found. Skipping 3D checkerboard plot elements.")
    except Exception:
        logger.exception("Error during checkerboard data loading or triangulation for 3D plot:")
        # checkerboard_positions_for_plot remains empty or partially filled

    fig = make_subplots(
        rows=3, cols=2,
        specs=[[{'type': 'polar'}, {'type': 'scene', 'rowspan': 3}], # Radar top-left
               [{'type': 'xy'},    None],                            # Reprojection mid-left
               [{'type': 'xy'},    None]],                           # Depth bottom-left
        subplot_titles=None, # Removed subplot titles
        column_widths=[0.35, 0.65], # Adjust column widths: more for scene
        # row_heights might be automatically handled with rowspan, or adjust if needed e.g. [0.33,0.33,0.33] for left column
    )

    # 1. 3D Camera Frustums and Checkerboards (Top-Right, Spanning all rows)
    if checkerboard_positions_for_plot: 
        frustum_traces, scene_layout_update = plot_camera_frustums_with_checkerboards_traces_and_layout(
            all_calib_data, checkerboard_positions_for_plot, image_size=(img_width, img_height)
        )
        for trace in frustum_traces:
            fig.add_trace(trace, row=1, col=2)
        fig.update_layout(scene1=scene_layout_update) # scene1 is the anchor for subplot at (1,2)
    else: 
        logger.info("Plotting basic camera frustums as checkerboard triangulation failed or data was missing.")
        if 'left_K' in all_calib_data and 'R' in all_calib_data and 'T' in all_calib_data:
            left_K = all_calib_data['left_K']
            right_K = all_calib_data['right_K']
            R_stereo = all_calib_data['R'] 
            T_stereo = all_calib_data['T']

            basic_traces = []
            # Use img_width, img_height defined earlier in the function
            left_frustum_traces, _ = create_camera_frustum_traces_and_layout(
                left_K, np.eye(3), np.zeros((3,1)), image_size=(img_width, img_height), frustum_scale=75, color='rgb(65, 105, 225)', name_prefix='Left '
            )
            basic_traces.extend(left_frustum_traces)
            right_frustum_traces, _ = create_camera_frustum_traces_and_layout(
                right_K, R_stereo, T_stereo, image_size=(img_width, img_height), frustum_scale=75, color='rgb(220, 20, 60)', name_prefix='Right '
            )
            basic_traces.extend(right_frustum_traces)
            for trace in basic_traces:
                fig.add_trace(trace, row=1, col=2)
            
            fig.update_layout(scene1=dict(
                xaxis_title_text="X (mm)", yaxis_title_text="Y (mm)", zaxis_title_text="Z (mm)", 
                aspectmode='data', camera=dict(up=dict(x=0,y=-1,z=0), center=dict(x=0,y=0,z=0), eye=dict(x=1.0, y=-2.5, z=1.5)) # Adjusted eye position
            ))

    # 2. Quality Metrics Radar (Top-Left) - MOVED
    if all_calib_data.get('quality_metrics'):
        radar_traces, polar_layout_update = plot_quality_metrics_radar_traces_and_layout(
            all_calib_data['quality_metrics']
        )
        for trace in radar_traces:
            fig.add_trace(trace, row=1, col=1) # New position: 1,1
        fig.update_layout(polar1=polar_layout_update) # polar1 for subplot at (1,1)
    else:
        logger.warning("Quality metrics not found. Skipping quality metrics radar subplot.")

    # 3. Reprojection Errors (Middle-Left) - MOVED
    if all_calib_data.get('reprojection_error_data'):
        error_traces, xaxis_layout, yaxis_layout = plot_reprojection_errors_traces_and_layout(
            all_calib_data['reprojection_error_data']
        )
        for trace in error_traces:
            fig.add_trace(trace, row=2, col=1) # New position: 2,1
        # This will be xaxis1, yaxis1 as it's the first XY subplot declared after polar
        fig.update_xaxes(title_text=xaxis_layout['title_text'], gridcolor=xaxis_layout['gridcolor'], zerolinecolor=xaxis_layout['zerolinecolor'], row=2, col=1)
        fig.update_yaxes(title_text=yaxis_layout['title_text'], gridcolor=yaxis_layout['gridcolor'], zerolinecolor=yaxis_layout['zerolinecolor'], row=2, col=1)
    else:
        logger.warning("Reprojection error data not found. Skipping reprojection error subplot.")

    # 4. Depth Resolution (Bottom-Left) - Stays, but subplot indices might change due to plot order
    if all_calib_data.get('quality_metrics'):
        depth_traces, xaxis_layout, yaxis_layout = plot_depth_resolution_traces_and_layout(
            all_calib_data['quality_metrics']
        )
        for trace in depth_traces:
            fig.add_trace(trace, row=3, col=1) # Stays at 3,1
        # This will be xaxis2, yaxis2 (or check fig.print_grid() output if unsure)
        fig.update_xaxes(title_text=xaxis_layout['title_text'], gridcolor=xaxis_layout['gridcolor'], zerolinecolor=xaxis_layout['zerolinecolor'], row=3, col=1)
        fig.update_yaxes(title_text=yaxis_layout['title_text'], gridcolor=yaxis_layout['gridcolor'], zerolinecolor=yaxis_layout['zerolinecolor'], row=3, col=1)
    else:
        logger.warning("Quality metrics not found (for depth resolution). Skipping depth resolution subplot.")

    # Global layout updates
    fig.update_layout(
        title_text=None, # Removed main title
        height=700,  # Reduced height
        width=1000, # Reduced width
        template="plotly_dark",
        paper_bgcolor="rgb(10, 10, 10)",
        plot_bgcolor="rgb(10, 10, 10)",
        showlegend=False # Globally disable legend
    )
    # Adjust legend for the scene specifically if needed, e.g., fig.layout.scene1.showlegend = True

    # Save the consolidated figure
    output_dir = calibration_dir 
    html_path = os.path.join(output_dir, "calibration_visualization_subplots.html")
    try:
        fig.write_html(html_path)
        logger.info(f"Saved consolidated interactive visualization to {html_path}")
    except Exception:
        logger.exception(f"Failed to save consolidated HTML to {html_path}")

    png_path = os.path.join(output_dir, "calibration_visualization_subplots.png")
    try:
        fig.write_image(png_path, scale=2) # Increased scale for better static image quality
        logger.info(f"Saved consolidated static visualization to {png_path}")
    except Exception as e:
        # Log full exception for Kaleido/etc. issues
        logger.exception(f"Failed to save consolidated static visualization to {png_path}: {e}")
        logger.info("This may be due to missing 'kaleido' package or other Plotly image export dependencies.")
    
    return fig

def load_calibration_data(calibration_dir):
    """
    Load calibration data from JSON files.
    
    Args:
        calibration_dir: Directory containing calibration results
        
    Returns:
        dict: Dictionary containing calibration data, or None on critical failure
    """
    data = {}
    required_files = {
        "camera_parameters.json": "camera_params",
        "stereo_parameters.json": "stereo_params",
        "rectification_parameters.json": "rect_params",
        "quality_metrics.json": "quality_metrics"
    }
    loaded_data = {}

    for filename, key_name in required_files.items():
        path = os.path.join(calibration_dir, filename)
        if not os.path.exists(path):
            logger.error(f"Critical file {filename} not found in {calibration_dir}. Cannot proceed with visualization.")
            return None
        with open(path, 'r') as f:
            loaded_data[key_name] = json.load(f)
    
    camera_params = loaded_data['camera_params']
    stereo_params = loaded_data['stereo_params']
    rect_params = loaded_data['rect_params']
    
    # Load reprojection error data (optional for some plots, but good to have)
    reprojection_error_data = None
    reprojection_errors_path = os.path.join(calibration_dir, "reprojection_errors.json")
    if os.path.exists(reprojection_errors_path):
        with open(reprojection_errors_path, 'r') as f:
            reprojection_error_data = json.load(f)
    else:
        logger.warning(f"{reprojection_errors_path} not found. Reprojection error plot may be empty.")
        reprojection_error_data = {'reprojection_errors': [], 'mean_error': 0} # Default structure

    # Convert lists back to numpy arrays
    for key in camera_params: camera_params[key] = np.array(camera_params[key])
    for key in stereo_params: stereo_params[key] = np.array(stereo_params[key])
    for key in rect_params:
        if key not in ['roi1', 'roi2']: rect_params[key] = np.array(rect_params[key])
    
    data.update({
        'left_K': camera_params['left_camera_matrix'],
        'left_dist': camera_params['left_dist_coeffs'],
        'right_K': camera_params['right_camera_matrix'],
        'right_dist': camera_params['right_dist_coeffs'],
        'R': stereo_params['R'], 'T': stereo_params['T'],
        'E': stereo_params['E'], 'F': stereo_params['F'],
        'R1': rect_params['R1'], 'R2': rect_params['R2'],
        'P1': rect_params['P1'], 'P2': rect_params['P2'], 'Q': rect_params['Q'],
        'roi1': rect_params['roi1'], 'roi2': rect_params['roi2'],
        'quality_metrics': loaded_data['quality_metrics'],
        'reprojection_error_data': reprojection_error_data
    })
    
    return data

# ============================================================================
# MONO CALIBRATION VISUALIZATION FUNCTIONS
# ============================================================================

def create_mono_camera_frustum_traces_and_layout(K, image_size=(720, 540), frustum_scale=100, color='blue', name_prefix=''):
    """
    Create single camera frustum traces and layout for mono calibration visualization.
    
    Args:
        K: Camera intrinsic matrix
        image_size: Image size (width, height)
        frustum_scale: Scale factor for visualization
        color: Color of the frustum
        name_prefix: Prefix for trace names
        
    Returns:
        tuple: (list of traces, list of frustum vertices)
    """
    # Camera center (at origin for mono)
    C = np.zeros(3)
    
    # Principal point and focal length
    cx, cy = K[0, 2], K[1, 2]
    fx, fy = K[0, 0], K[1, 1]
    
    # Image corners in normalized coordinates
    width, height = image_size
    corners = np.array([
        [0, 0],          # Top-left
        [width, 0],      # Top-right
        [width, height], # Bottom-right
        [0, height]      # Bottom-left
    ])
    
    # Convert to camera coordinates
    corners_norm = np.zeros((4, 3))
    for i, (x, y) in enumerate(corners):
        # Normalized coordinates
        corners_norm[i, 0] = (x - cx) / fx
        corners_norm[i, 1] = (y - cy) / fy
        corners_norm[i, 2] = 1.0
    
    # Scale for visualization
    corners_norm *= frustum_scale
    
    # For mono, camera is at origin, so corners are already in world coordinates
    corners_world = corners_norm
    
    # Create frustum vertices
    vertices = np.vstack([C, corners_world])
    
    # Create frustum faces (triangles)
    faces = [
        [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1],  # Side faces
        [1, 2, 3], [1, 3, 4]  # Base face (split into two triangles)
    ]
    
    frustum_trace = go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=[face[0] for face in faces],
        j=[face[1] for face in faces],
        k=[face[2] for face in faces],
        opacity=0.5,
        color=color,
        name=f'{name_prefix}Camera Frustum',
        showlegend=False
    )
    
    return [frustum_trace], vertices

def triangulate_mono_checkerboards(object_points, corners, camera_matrix, dist_coeffs, checkerboard_size=(11, 8), square_size=25.0):
    """
    Triangulate 3D positions of checkerboards from mono camera using solvePnP.
    
    Args:
        object_points: List of object points
        corners: List of corner points in images
        camera_matrix: Camera intrinsic matrix
        dist_coeffs: Distortion coefficients
        checkerboard_size: Size of the checkerboard (width, height)
        square_size: Size of checkerboard squares in mm
        
    Returns:
        list: List of 3D checkerboard positions and orientations
    """
    if not object_points:
        logger.error("Error: No object points found for mono triangulation. Skipping checkerboard triangulation.")
        return []

    # Create checkerboard rectangle template
    checkerboard_rect = create_checkerboard_rectangle(
        object_points[0], width=checkerboard_size[0], height=checkerboard_size[1], square_size=square_size
    )
    
    # Initialize list for 3D checkerboard positions
    checkerboard_positions = []
    
    # Triangulate each checkerboard using solvePnP
    for i in range(len(object_points)):
        # Get corner points
        img_pts = corners[i].reshape(-1, 2)
        
        # Use solvePnP to find pose
        success, rvec, tvec = cv2.solvePnP(
            object_points[i], img_pts, camera_matrix, dist_coeffs
        )
        
        if not success:
            logger.warning(f"Failed to solve PnP for checkerboard {i}")
            continue
        
        # Convert rotation vector to rotation matrix
        R, _ = cv2.Rodrigues(rvec)
        
        # Transform the checkerboard rectangle to world space
        rect_world = (R @ checkerboard_rect.T).T + tvec.flatten()
        
        # Calculate checkerboard center
        center = np.mean(rect_world, axis=0)
        
        # Store checkerboard position and orientation
        checkerboard_positions.append({
            'center': center,
            'corners': rect_world,
            'R': R,
            't': tvec.flatten()
        })
    
    return checkerboard_positions

def plot_mono_camera_frustum_with_checkerboards_traces_and_layout(calib_data, checkerboard_positions, image_size=(720, 540)):
    """
    Create traces and layout for 3D plot of mono camera frustum and checkerboard positions.
    
    Args:
        calib_data: Calibration data dictionary
        checkerboard_positions: List of 3D checkerboard positions
        image_size: Tuple (width, height) of the camera image resolution
        
    Returns:
        tuple: (list of traces, dict for scene layout)
    """
    traces = []
    
    # Extract calibration data
    K = calib_data['camera_matrix']
    
    # Create camera frustum
    frustum_traces, frustum_vertices = create_mono_camera_frustum_traces_and_layout(
        K, image_size=image_size, frustum_scale=75, color='rgb(65, 105, 225)', name_prefix=''
    )
    traces.extend(frustum_traces)
    
    # Generate distinct colors for checkerboards
    num_checkerboards = len(checkerboard_positions)
    checkerboard_colors = generate_distinct_colors(num_checkerboards)
    
    all_points_for_bounds = []
    all_points_for_bounds.extend(frustum_vertices)

    # Add checkerboards as rectangles
    for i, checkerboard in enumerate(checkerboard_positions):
        corners = checkerboard['corners']
        all_points_for_bounds.extend(corners)
        
        # Add checkerboard as a mesh (two triangles for a rectangle)
        traces.append(go.Mesh3d(
            x=corners[:, 0], y=corners[:, 1], z=corners[:, 2],
            i=[0, 0], j=[1, 2], k=[2, 3], # Defines two triangles (0,1,2) and (0,2,3)
            opacity=0.6, color=checkerboard_colors[i], showlegend=False
        ))
        # Add a small scatter point at the center of each checkerboard for legend
        center = np.mean(corners, axis=0)
        traces.append(go.Scatter3d(
            x=[center[0]], y=[center[1]], z=[center[2]],
            mode='markers', marker=dict(color=checkerboard_colors[i], size=3),
            name=f'Board {i+1}', showlegend=False
        ))

    # Add coordinate axes
    axis_length = 50  # Fixed length for mono
    origin = np.zeros(3)
    
    traces.append(go.Scatter3d(
        x=[origin[0], origin[0] + axis_length], y=[origin[1], origin[1]], z=[origin[2], origin[2]],
        mode='lines', line=dict(color='red', width=3), name='X-axis', showlegend=False
    ))
    traces.append(go.Scatter3d(
        x=[origin[0], origin[0]], y=[origin[1], origin[1] + axis_length], z=[origin[2], origin[2]],
        mode='lines', line=dict(color='green', width=3), name='Y-axis', showlegend=False
    ))
    traces.append(go.Scatter3d(
        x=[origin[0], origin[0]], y=[origin[1], origin[1]], z=[origin[2], origin[2] + axis_length],
        mode='lines', line=dict(color='blue', width=3), name='Z-axis', showlegend=False
    ))

    # Calculate ranges for scene axes
    scene_layout = {
        'xaxis': {'title_text': "X (mm)", 'gridcolor': "rgb(50,50,50)", 'zerolinecolor': "rgb(50,50,50)"},
        'yaxis': {'title_text': "Y (mm)", 'gridcolor': "rgb(50,50,50)", 'zerolinecolor': "rgb(50,50,50)"},
        'zaxis': {'title_text': "Z (mm)", 'gridcolor': "rgb(50,50,50)", 'zerolinecolor': "rgb(50,50,50)"},
        'aspectmode': 'data', 
        'camera': dict(up=dict(x=0,y=-1,z=0), center=dict(x=0,y=0,z=0), eye=dict(x=-0.5, y=-0.5, z=-2.5))
    }
    
    if all_points_for_bounds:
        all_points_np = np.array(all_points_for_bounds)
        x_min, x_max = np.min(all_points_np[:, 0]), np.max(all_points_np[:, 0])
        y_min, y_max = np.min(all_points_np[:, 1]), np.max(all_points_np[:, 1])
        z_min, z_max = np.min(all_points_np[:, 2]), np.max(all_points_np[:, 2])
        
        padding = 50  # Fixed padding for mono
        scene_layout['xaxis']['range'] = [x_min - padding, x_max + padding]
        scene_layout['yaxis']['range'] = [y_min - padding, y_max + padding]
        scene_layout['zaxis']['range'] = [z_min - padding, z_max + padding]
    
    return traces, scene_layout

def plot_mono_quality_metrics_radar_traces_and_layout(quality_metrics):
    """
    Create traces and layout for radar chart of mono calibration quality metrics.
    
    Args:
        quality_metrics: Dictionary containing quality metrics
        
    Returns:
        tuple: (list of traces, dict for polar layout)
    """
    traces = []
    # Select metrics for radar chart - adapted for mono calibration
    metric_definitions = {
        'corner_detection_rate': ('Corner Detect Rate', 1.0, False),
        'overall_quality_score': ('Overall Quality', 1.0, False),
        'calibration_error': ('Calib Error (px)', 0.5, True), # Target < 0.5px for mono
        'horizontal_fov_degrees': ('Horizontal FOV', 90.0, False), # Normalize to 90 degrees
        'vertical_fov_degrees': ('Vertical FOV', 90.0, False) # Normalize to 90 degrees
    }
    
    theta = [] # Labels for radar axes
    r_values = [] # Normalized values for radar
    
    for key, (label, max_val, lower_is_better) in metric_definitions.items():
        if key in quality_metrics:
            theta.append(label)
            value = quality_metrics[key]
            if lower_is_better:
                # Normalize so 1 is best (at 0 error), 0 is worst (at max_val error)
                normalized_value = max(0, 1.0 - (value / max_val))
            else:
                normalized_value = value / max_val
            r_values.append(min(1.0, max(0, normalized_value))) # Ensure strictly 0-1

    if theta and r_values:
        traces.append(go.Scatterpolar(
            r=r_values, theta=theta, fill='toself',
            fillcolor='rgba(65, 105, 225, 0.5)',
            line=dict(color='rgba(65, 105, 225, 1.0)', width=2),
            name='Quality Metrics', showlegend=False
        ))
    
    polar_layout = dict(
        radialaxis=dict(visible=True, range=[0, 1], gridcolor='rgb(50,50,50)'),
        angularaxis=dict(gridcolor='rgb(50,50,50)'),
        bgcolor='rgb(30,30,30)'
    )
    
    return traces, polar_layout

def load_mono_calibration_data(calibration_dir):
    """
    Load mono calibration data from JSON files.
    
    Args:
        calibration_dir: Directory containing calibration results
        
    Returns:
        dict: Dictionary containing calibration data, or None on critical failure
    """
    data = {}
    required_files = {
        "camera_parameters.json": "camera_params",
        "quality_metrics.json": "quality_metrics"
    }
    loaded_data = {}

    for filename, key_name in required_files.items():
        path = os.path.join(calibration_dir, filename)
        if not os.path.exists(path):
            logger.error(f"Critical file {filename} not found in {calibration_dir}. Cannot proceed with visualization.")
            return None
        with open(path, 'r') as f:
            loaded_data[key_name] = json.load(f)
    
    camera_params = loaded_data['camera_params']
    
    # Load reprojection error data (optional)
    reprojection_error_data = None
    reprojection_errors_path = os.path.join(calibration_dir, "reprojection_errors.json")
    if os.path.exists(reprojection_errors_path):
        with open(reprojection_errors_path, 'r') as f:
            reprojection_error_data = json.load(f)
    else:
        logger.warning(f"{reprojection_errors_path} not found. Reprojection error plot may be empty.")
        reprojection_error_data = {'reprojection_errors': [], 'mean_error': 0}

    # Convert lists back to numpy arrays
    for key in camera_params: 
        camera_params[key] = np.array(camera_params[key])
    
    data.update({
        'camera_matrix': camera_params['camera_matrix'],
        'dist_coeffs': camera_params['dist_coeffs'],
        'quality_metrics': loaded_data['quality_metrics'],
        'reprojection_error_data': reprojection_error_data
    })
    
    return data

def visualize_mono_calibration_results(calibration_dir):
    """
    Visualize all mono calibration results in a single figure with subplots 
    and save it as an interactive HTML file and a static image.
    
    Args:
        calibration_dir (str): Directory containing calibration data
        
    Returns:
        plotly.graph_objects.Figure or None: Consolidated plot figure, or None on failure.
    """
    logger.info(f"Visualizing consolidated mono calibration results from {calibration_dir}...")
    
    all_calib_data = load_mono_calibration_data(calibration_dir)
    if not all_calib_data:
        logger.error("Failed to load main calibration data. Skipping all visualizations.")
        return None

    # Prepare checkerboard positions for the 3D plot
    checkerboard_positions_for_plot = []
    try:
        corner_data_path = os.path.join(calibration_dir, "corner_data.json")
        if os.path.exists(corner_data_path):
            with open(corner_data_path, 'r') as f:
                corner_data = json.load(f)
            
            required_calib_keys = ['camera_matrix', 'dist_coeffs']
            required_corner_keys = ['object_points', 'corners', 'checkerboard_size', 'square_size']

            if not all(key in all_calib_data for key in required_calib_keys):
                logger.warning("Missing some camera parameters. Cannot triangulate for 3D plot.")
            elif not all(key in corner_data for key in required_corner_keys):
                logger.warning("Missing required keys in corner_data.json. Skipping 3D checkerboard plot.")
            elif not corner_data['object_points']:
                 logger.warning("object_points list is empty in corner_data.json. Skipping 3D checkerboard plot.")
            else:
                object_points_np = [np.array(op) for op in corner_data['object_points']]
                corners_np = [np.array(c) for c in corner_data['corners']]
                cs_config = tuple(corner_data['checkerboard_size'])
                sq_config = float(corner_data['square_size'])
                
                # Estimate image size from camera matrix
                img_width, img_height = 1280, 720 # Default placeholder
                if 'camera_matrix' in all_calib_data:
                    img_width = int(all_calib_data['camera_matrix'][0,2] * 2)
                    img_height = int(all_calib_data['camera_matrix'][1,2] * 2)
                logger.info(f"Using image size for frustum: ({img_width}, {img_height})")

                logger.info("Attempting to triangulate checkerboards for 3D plot...")
                checkerboard_positions_for_plot = triangulate_mono_checkerboards(
                    object_points_np, corners_np, all_calib_data['camera_matrix'], 
                    all_calib_data['dist_coeffs'], checkerboard_size=cs_config, square_size=sq_config
                )
                if checkerboard_positions_for_plot:
                    logger.info(f"Successfully triangulated {len(checkerboard_positions_for_plot)} checkerboard positions.")
                else:
                    logger.warning("Triangulation resulted in no checkerboard positions for 3D plot.")
        else:
            logger.warning(f"{corner_data_path} not found. Skipping 3D checkerboard plot elements.")
    except Exception:
        logger.exception("Error during checkerboard data loading or triangulation for 3D plot:")
        # checkerboard_positions_for_plot remains empty or partially filled

    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{'type': 'polar'}, {'type': 'scene', 'rowspan': 2}], # Radar top-left, 3D spans both rows
               [{'type': 'xy'},    None]],                            # Reprojection bottom-left
        subplot_titles=None,
        column_widths=[0.35, 0.65], # Adjust column widths: more for scene
    )

    # 1. 3D Camera Frustum and Checkerboards (Right, Spanning both rows)
    if checkerboard_positions_for_plot: 
        frustum_traces, scene_layout_update = plot_mono_camera_frustum_with_checkerboards_traces_and_layout(
            all_calib_data, checkerboard_positions_for_plot, image_size=(img_width, img_height)
        )
        for trace in frustum_traces:
            fig.add_trace(trace, row=1, col=2)
        fig.update_layout(scene1=scene_layout_update)
    else: 
        logger.info("Plotting basic camera frustum as checkerboard triangulation failed or data was missing.")
        if 'camera_matrix' in all_calib_data:
            K = all_calib_data['camera_matrix']

            basic_traces = []
            # Use img_width, img_height defined earlier in the function
            frustum_traces, _ = create_mono_camera_frustum_traces_and_layout(
                K, image_size=(img_width, img_height), frustum_scale=75, color='rgb(65, 105, 225)', name_prefix=''
            )
            basic_traces.extend(frustum_traces)
            for trace in basic_traces:
                fig.add_trace(trace, row=1, col=2)
            
            fig.update_layout(scene1=dict(
                xaxis_title_text="X (mm)", yaxis_title_text="Y (mm)", zaxis_title_text="Z (mm)", 
                aspectmode='data', camera=dict(up=dict(x=0,y=-1,z=0), center=dict(x=0,y=0,z=0), eye=dict(x=1.0, y=-2.5, z=1.5))
            ))

    # 2. Quality Metrics Radar (Top-Left)
    if all_calib_data.get('quality_metrics'):
        radar_traces, polar_layout_update = plot_mono_quality_metrics_radar_traces_and_layout(
            all_calib_data['quality_metrics']
        )
        for trace in radar_traces:
            fig.add_trace(trace, row=1, col=1)
        fig.update_layout(polar1=polar_layout_update)
    else:
        logger.warning("Quality metrics not found. Skipping quality metrics radar subplot.")

    # 3. Reprojection Errors (Bottom-Left)
    if all_calib_data.get('reprojection_error_data'):
        error_traces, xaxis_layout, yaxis_layout = plot_reprojection_errors_traces_and_layout(
            all_calib_data['reprojection_error_data']
        )
        for trace in error_traces:
            fig.add_trace(trace, row=2, col=1)
        fig.update_xaxes(title_text=xaxis_layout['title_text'], gridcolor=xaxis_layout['gridcolor'], zerolinecolor=xaxis_layout['zerolinecolor'], row=2, col=1)
        fig.update_yaxes(title_text=yaxis_layout['title_text'], gridcolor=yaxis_layout['gridcolor'], zerolinecolor=yaxis_layout['zerolinecolor'], row=2, col=1)
    else:
        logger.warning("Reprojection error data not found. Skipping reprojection error subplot.")

    # Global layout updates
    fig.update_layout(
        title_text=None,
        height=600,  # Reduced height for 2x2 layout
        width=1000,
        template="plotly_dark",
        paper_bgcolor="rgb(10, 10, 10)",
        plot_bgcolor="rgb(10, 10, 10)",
        showlegend=False
    )

    # Save the consolidated figure
    output_dir = calibration_dir 
    html_path = os.path.join(output_dir, "mono_calibration_visualization.html")
    try:
        fig.write_html(html_path)
        logger.info(f"Saved consolidated interactive visualization to {html_path}")
    except Exception:
        logger.exception(f"Failed to save consolidated HTML to {html_path}")

    png_path = os.path.join(output_dir, "mono_calibration_visualization.png")
    try:
        fig.write_image(png_path, scale=2)
        logger.info(f"Saved consolidated static visualization to {png_path}")
    except Exception as e:
        logger.exception(f"Failed to save consolidated static visualization to {png_path}: {e}")
        logger.info("This may be due to missing 'kaleido' package or other Plotly image export dependencies.")
    
    return fig
