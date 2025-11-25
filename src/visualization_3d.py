"""
3D visualization of camera poses and L-frame using Plotly.

This module creates interactive 3D visualizations showing:
- L-frame structure and coordinate system
- Camera positions and orientations
- Camera frustums (field of view)
- Coordinate axes for each camera
"""

import numpy as np
import plotly.graph_objects as go
from typing import Dict, List, Any, Tuple, Optional
from config import VisualizationConfig, LFrameGeometry, VISUALIZATION_3D_FILE


def create_camera_frustum(position: np.ndarray, 
                         rotation_matrix: np.ndarray, 
                         camera_matrix: np.ndarray, 
                         scale: float = None, 
                         color: str = 'blue', 
                         name: str = 'Camera') -> List[go.Scatter3d]:
    """
    Create camera frustum traces for 3D visualization.
    
    Args:
        position: Camera position (x, y, z)
        rotation_matrix: Camera rotation matrix (3x3)
        camera_matrix: Camera intrinsic matrix
        scale: Frustum scale factor (uses config default if None)
        color: Color for the frustum
        name: Name for the trace
        
    Returns:
        list: Plotly traces for the camera frustum
    """
    if scale is None:
        scale = VisualizationConfig.FRUSTUM_SCALE
    
    # Camera intrinsic parameters
    fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
    cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
    
    # Image size from config
    width, height = VisualizationConfig.CAMERA_IMAGE_SIZE
    
    # Define frustum corners in normalized camera coordinates
    corners_norm = np.array([
        [-cx/fx, -cy/fy, 1],  # Top-left
        [(width-cx)/fx, -cy/fy, 1],  # Top-right
        [(width-cx)/fx, (height-cy)/fy, 1],  # Bottom-right
        [-cx/fx, (height-cy)/fy, 1]   # Bottom-left
    ]) * scale
    
    # Transform to world coordinates
    corners_world = (rotation_matrix @ corners_norm.T).T + position
    
    # Camera center
    camera_center = position
    
    # Create frustum traces
    traces = []
    
    # Draw lines from camera center to each corner
    for i, corner in enumerate(corners_world):
        traces.append(go.Scatter3d(
            x=[camera_center[0], corner[0]],
            y=[camera_center[1], corner[1]],
            z=[camera_center[2], corner[2]],
            mode='lines',
            line=dict(color=color, width=3),
            name=f'{name}_edge_{i}',
            showlegend=False
        ))
    
    # Draw frustum base (rectangle)
    frustum_base_x = [corners_world[0, 0], corners_world[1, 0], 
                      corners_world[2, 0], corners_world[3, 0], corners_world[0, 0]]
    frustum_base_y = [corners_world[0, 1], corners_world[1, 1], 
                      corners_world[2, 1], corners_world[3, 1], corners_world[0, 1]]
    frustum_base_z = [corners_world[0, 2], corners_world[1, 2], 
                      corners_world[2, 2], corners_world[3, 2], corners_world[0, 2]]
    
    traces.append(go.Scatter3d(
        x=frustum_base_x,
        y=frustum_base_y,
        z=frustum_base_z,
        mode='lines',
        line=dict(color=color, width=4),
        name=f'{name}_base',
        showlegend=False
    ))
    
    # Add camera center point
    traces.append(go.Scatter3d(
        x=[camera_center[0]],
        y=[camera_center[1]],
        z=[camera_center[2]],
        mode='markers',
        marker=dict(size=8, color=color, symbol='diamond'),
        name=name,
        showlegend=True
    ))
    
    return traces


def create_coordinate_axes(position: np.ndarray, 
                          rotation_matrix: np.ndarray, 
                          scale: float = None, 
                          name_prefix: str = '') -> List[go.Scatter3d]:
    """
    Create coordinate axes traces for 3D visualization.
    
    Args:
        position: Origin position (x, y, z)
        rotation_matrix: Rotation matrix (3x3)
        scale: Axis length (uses config default if None)
        name_prefix: Prefix for trace names
        
    Returns:
        list: Plotly traces for coordinate axes
    """
    if scale is None:
        scale = VisualizationConfig.CAMERA_AXIS_SCALE
    
    traces = []
    
    # Define axis vectors in local coordinates
    axes = {
        'X': ([scale, 0, 0], 'red'),
        'Y': ([0, scale, 0], 'green'), 
        'Z': ([0, 0, scale], 'blue')
    }
    
    for axis_name, (axis_vector, color) in axes.items():
        # Transform axis vector to world coordinates
        world_vector = rotation_matrix @ np.array(axis_vector)
        end_point = position + world_vector
        
        # Create axis line
        traces.append(go.Scatter3d(
            x=[position[0], end_point[0]],
            y=[position[1], end_point[1]],
            z=[position[2], end_point[2]],
            mode='lines+markers',
            line=dict(color=color, width=6),
            marker=dict(size=[4, 8], color=color, symbol=['circle', 'diamond']),
            name=f'{name_prefix}{axis_name}',
            showlegend=False
        ))
    
    return traces


def create_lframe_visualization() -> List[go.Scatter3d]:
    """
    Create L-frame structure visualization.
    
    Returns:
        list: Plotly traces for the L-frame
    """
    traces = []
    
    # L-frame geometry points
    lframe_points = LFrameGeometry.get_3d_points()
    
    # Draw L-frame structure
    # Long leg
    traces.append(go.Scatter3d(
        x=[0, 100], y=[0, 0], z=[0, 0],
        mode='lines+markers',
        line=dict(color='orange', width=8),
        marker=dict(size=6, color='orange'),
        name='L-Frame Long Leg',
        showlegend=True
    ))
    
    # Short leg  
    traces.append(go.Scatter3d(
        x=[0, 0], y=[0, 60], z=[0, 0],
        mode='lines+markers',
        line=dict(color='orange', width=8),
        marker=dict(size=6, color='orange'),
        name='L-Frame Short Leg',
        showlegend=False
    ))
    
    # Markers
    traces.append(go.Scatter3d(
        x=lframe_points[:, 0],
        y=lframe_points[:, 1], 
        z=lframe_points[:, 2],
        mode='markers+text',
        marker=dict(size=10, color='red', symbol='circle'),
        text=['Corner', 'Long End', 'Short End', 'Middle'],
        textposition='top center',
        name='L-Frame Markers',
        showlegend=True
    ))
    
    # L-frame coordinate axes
    lframe_axes = create_coordinate_axes(
        position=np.array([0, 0, 0]),
        rotation_matrix=np.eye(3),
        scale=VisualizationConfig.LFRAME_AXIS_SCALE,
        name_prefix='L-Frame_'
    )
    traces.extend(lframe_axes)
    
    return traces


def create_convergence_point_visualization(convergence_info: Dict[str, Any]) -> List[go.Scatter3d]:
    """
    Create visualization traces for the camera convergence point.
    
    Args:
        convergence_info: Convergence point information from calculate_camera_convergence_point
        
    Returns:
        list: Plotly traces for convergence point visualization
    """
    traces = []
    
    if convergence_info is None:
        return traces
    
    # Get convergence point
    conv_point = convergence_info['point']
    convergence_pos = np.array([conv_point['x'], conv_point['y'], conv_point['z']])
    
    # Add convergence point as a large sphere
    traces.append(go.Scatter3d(
        x=[convergence_pos[0]],
        y=[convergence_pos[1]],
        z=[convergence_pos[2]],
        mode='markers+text',
        marker=dict(size=15, color='gold', symbol='diamond', 
                   line=dict(color='orange', width=2)),
        text=['Convergence Point'],
        textposition='top center',
        name='Optical Axes Convergence',
        showlegend=True
    ))
    
    # Draw lines from each camera to the convergence point (optical axes)
    for i, camera_info in enumerate(convergence_info['camera_info']):
        camera_pos = camera_info['position']
        z_direction = camera_info['z_direction']
        
        # Extend the optical axis line to show convergence
        # Find the point on the optical axis closest to convergence point
        to_conv = convergence_pos - camera_pos
        projection_length = np.dot(to_conv, z_direction)
        closest_point_on_axis = camera_pos + projection_length * z_direction
        
        # Draw optical axis line from camera to beyond convergence point
        line_end = camera_pos + projection_length * 1.2 * z_direction  # Extend 20% beyond
        
        camera_name = camera_info['name'].replace('.png', '').replace('lframe-', '')
        color = VisualizationConfig.CAMERA_COLORS[i % len(VisualizationConfig.CAMERA_COLORS)]
        
        traces.append(go.Scatter3d(
            x=[camera_pos[0], line_end[0]],
            y=[camera_pos[1], line_end[1]],
            z=[camera_pos[2], line_end[2]],
            mode='lines',
            line=dict(color=color, width=4, dash='dash'),
            name=f'{camera_name} Optical Axis',
            showlegend=False
        ))
        
        # Add a small marker at the closest point on each optical axis
        traces.append(go.Scatter3d(
            x=[closest_point_on_axis[0]],
            y=[closest_point_on_axis[1]],
            z=[closest_point_on_axis[2]],
            mode='markers',
            marker=dict(size=6, color=color, symbol='circle'),
            name=f'{camera_name} Closest Point',
            showlegend=False
        ))
    
    # Add distance information as annotations would be complex in 3D,
    # so we'll add a summary text point
    summary_pos = convergence_pos + np.array([0, 0, 50])  # Slightly above convergence point
    mean_dist = convergence_info['mean_distance']
    traces.append(go.Scatter3d(
        x=[summary_pos[0]],
        y=[summary_pos[1]],
        z=[summary_pos[2]],
        mode='markers+text',
        marker=dict(size=1, color='rgba(0,0,0,0)'),  # Invisible marker
        text=[f'Mean Distance: {mean_dist:.1f}mm'],
        textposition='middle center',
        name='Convergence Info',
        showlegend=False
    ))
    
    return traces


def create_system_coordinate_frame_visualization(system_frame: Dict[str, Any]) -> List[go.Scatter3d]:
    """
    Create visualization traces for the system coordinate frame.
    
    Args:
        system_frame: System coordinate frame information
        
    Returns:
        list: Plotly traces for system coordinate frame visualization
    """
    traces = []
    
    if system_frame is None:
        return traces
    
    # Get system frame origin and rotation
    origin = system_frame['origin']
    system_origin = np.array([origin['x'], origin['y'], origin['z']])
    system_rotation = np.array(system_frame['rotation_matrix'])
    
    # Create larger, more prominent coordinate axes for the system frame
    axis_length = VisualizationConfig.LFRAME_AXIS_SCALE * 1.5  # Larger than camera axes
    
    axes_info = [
        ('X', [axis_length, 0, 0], 'red', 'System X-Axis'),
        ('Y', [0, axis_length, 0], 'green', 'System Y-Axis'),
        ('Z', [0, 0, axis_length], 'blue', 'System Z-Axis')
    ]
    
    for axis_name, axis_vector, color, label in axes_info:
        # Transform axis vector to world coordinates
        world_vector = system_rotation @ np.array(axis_vector)
        end_point = system_origin + world_vector
        
        # Create prominent axis line with arrow effect
        traces.append(go.Scatter3d(
            x=[system_origin[0], end_point[0]],
            y=[system_origin[1], end_point[1]],
            z=[system_origin[2], end_point[2]],
            mode='lines+markers',
            line=dict(color=color, width=8),  # Thicker lines
            marker=dict(size=[6, 12], color=color, symbol=['circle', 'diamond']),
            name=label,
            showlegend=True
        ))
        
        # Add axis labels
        label_pos = system_origin + world_vector * 1.1  # Slightly beyond end
        traces.append(go.Scatter3d(
            x=[label_pos[0]],
            y=[label_pos[1]],
            z=[label_pos[2]],
            mode='text',
            text=[f'System {axis_name}'],
            textfont=dict(size=14, color=color),
            showlegend=False
        ))
    
    # Add system origin marker
    traces.append(go.Scatter3d(
        x=[system_origin[0]],
        y=[system_origin[1]],
        z=[system_origin[2]],
        mode='markers+text',
        marker=dict(size=20, color='black', symbol='diamond', 
                   line=dict(color='white', width=3)),
        text=['System Origin'],
        textposition='top center',
        textfont=dict(size=12, color='black'),
        name='System Origin',
        showlegend=True
    ))
    
    # Add information about the system frame
    info_pos = system_origin + np.array([0, 0, -30])  # Below origin
    source_camera = system_frame['source_camera'].replace('.png', '').replace('lframe-', '')
    error = system_frame['source_reprojection_error']
    
    traces.append(go.Scatter3d(
        x=[info_pos[0]],
        y=[info_pos[1]], 
        z=[info_pos[2]],
        mode='text',
        text=[f'Based on: {source_camera}<br>Error: {error:.3f}px'],
        textfont=dict(size=10, color='black'),
        showlegend=False
    ))
    
    return traces


def create_3d_pose_visualization(pose_results: Dict[str, Any], 
                                camera_matrix: np.ndarray, 
                                convergence_info: Optional[Dict[str, Any]] = None,
                                system_frame: Optional[Dict[str, Any]] = None,
                                output_file: Optional[str] = None,
                                show_browser: bool = True) -> go.Figure:
    """
    Create comprehensive 3D visualization of camera poses and L-frame.
    
    Args:
        pose_results: Dictionary of pose estimation results
        camera_matrix: Camera intrinsic matrix
        convergence_info: Optional convergence point information
        system_frame: Optional system coordinate frame information
        output_file: Output HTML file path (uses config default if None)
        show_browser: Whether to attempt to open in browser
        
    Returns:
        plotly.graph_objects.Figure: The created figure
    """
    if output_file is None:
        output_file = str(VISUALIZATION_3D_FILE)
    
    print("🎨 Creating 3D visualization...")
    
    fig = go.Figure()
    
    # Add L-frame visualization
    lframe_traces = create_lframe_visualization()
    for trace in lframe_traces:
        fig.add_trace(trace)
    
    # Add convergence point visualization if available
    if convergence_info is not None:
        convergence_traces = create_convergence_point_visualization(convergence_info)
        for trace in convergence_traces:
            fig.add_trace(trace)
        print(f"✨ Added convergence point visualization")
    
    # Add system coordinate frame visualization if available
    if system_frame is not None:
        system_traces = create_system_coordinate_frame_visualization(system_frame)
        for trace in system_traces:
            fig.add_trace(trace)
        print(f"🎯 Added system coordinate frame visualization")
    
    # Add each camera pose
    successful_poses = [(name, result) for name, result in pose_results.items() 
                       if result.get('success', False)]
    
    for i, (image_name, result) in enumerate(successful_poses):
        # Get camera pose data
        pos = result['camera_pose_in_lframe']['position_mm']
        camera_position = np.array([pos['x'], pos['y'], pos['z']])
        rotation_matrix = np.array(result['camera_pose_in_lframe']['rotation_matrix'])
        
        # Get color for this camera
        color = VisualizationConfig.CAMERA_COLORS[i % len(VisualizationConfig.CAMERA_COLORS)]
        camera_name = image_name.replace('.png', '').replace('lframe-', '')
        
        # Create camera frustum
        frustum_traces = create_camera_frustum(
            position=camera_position,
            rotation_matrix=rotation_matrix,
            camera_matrix=camera_matrix,
            color=color,
            name=f'Camera {camera_name}'
        )
        
        for trace in frustum_traces:
            fig.add_trace(trace)
        
        # Add camera coordinate axes
        camera_axes = create_coordinate_axes(
            position=camera_position,
            rotation_matrix=rotation_matrix,
            name_prefix=f'Cam{i+1}_'
        )
        
        for trace in camera_axes:
            fig.add_trace(trace)
    
    # Update layout
    fig.update_layout(
        title={
            'text': VisualizationConfig.PLOT_TITLE,
            'x': 0.5,
            'font': {'size': 20}
        },
        scene=dict(
            xaxis_title='X (mm)',
            yaxis_title='Y (mm)',
            zaxis_title='Z (mm)',
            aspectmode='data',
            camera=dict(
                up=dict(x=0, y=0, z=1),
                center=dict(x=0, y=0, z=0),
                eye=dict(x=1.5, y=1.5, z=1.5)
            ),
            bgcolor='rgb(240, 240, 240)'
        ),
        width=VisualizationConfig.PLOT_WIDTH,
        height=VisualizationConfig.PLOT_HEIGHT,
        template=VisualizationConfig.PLOT_TEMPLATE
    )
    
    # Save the visualization
    fig.write_html(output_file)
    print(f"💾 3D visualization saved to: {output_file}")
    
    # Show in browser if requested
    if show_browser:
        try:
            fig.show()
            print("🌐 Visualization opened in browser")
        except Exception as e:
            print(f"📱 Could not open in browser: {e}")
    
    return fig


def create_pose_comparison_plot(pose_results: Dict[str, Any]) -> go.Figure:
    """
    Create a comparison plot of camera positions and orientations.
    
    Args:
        pose_results: Dictionary of pose estimation results
        
    Returns:
        plotly.graph_objects.Figure: Comparison plot
    """
    successful_poses = [(name, result) for name, result in pose_results.items() 
                       if result.get('success', False)]
    
    if not successful_poses:
        print("❌ No successful poses to compare")
        return go.Figure()
    
    # Extract data for plotting
    image_names = []
    positions = {'x': [], 'y': [], 'z': []}
    distances = []
    errors = []
    
    for image_name, result in successful_poses:
        pos = result['camera_pose_in_lframe']['position_mm']
        image_names.append(image_name.replace('.png', '').replace('lframe-', ''))
        positions['x'].append(pos['x'])
        positions['y'].append(pos['y'])
        positions['z'].append(pos['z'])
        distances.append(result['camera_pose_in_lframe']['distance_mm'])
        errors.append(result['reprojection_error'])
    
    # Create subplots
    from plotly.subplots import make_subplots
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Camera Positions', 'Distance from Origin', 
                       'Reprojection Errors', 'Position Components'),
        specs=[[{'type': 'scatter3d'}, {'type': 'bar'}],
               [{'type': 'bar'}, {'type': 'bar'}]]
    )
    
    # 3D position plot
    fig.add_trace(
        go.Scatter3d(
            x=positions['x'], y=positions['y'], z=positions['z'],
            mode='markers+text',
            marker=dict(size=10, color=distances, colorscale='Viridis'),
            text=image_names,
            textposition='top center',
            name='Camera Positions'
        ),
        row=1, col=1
    )
    
    # Distance plot
    fig.add_trace(
        go.Bar(x=image_names, y=distances, name='Distance (mm)'),
        row=1, col=2
    )
    
    # Error plot
    fig.add_trace(
        go.Bar(x=image_names, y=errors, name='Reprojection Error (px)'),
        row=2, col=1
    )
    
    # Position components
    fig.add_trace(
        go.Bar(x=image_names, y=positions['x'], name='X Position', marker_color='red'),
        row=2, col=2
    )
    fig.add_trace(
        go.Bar(x=image_names, y=positions['y'], name='Y Position', marker_color='green'),
        row=2, col=2
    )
    fig.add_trace(
        go.Bar(x=image_names, y=positions['z'], name='Z Position', marker_color='blue'),
        row=2, col=2
    )
    
    fig.update_layout(
        title='Camera Pose Comparison Analysis',
        height=800,
        template=VisualizationConfig.PLOT_TEMPLATE
    )
    
    return fig
