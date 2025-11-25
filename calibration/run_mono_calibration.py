#!/usr/bin/env python3
"""
OpenCV Mono Calibration Runner

This script runs the complete mono calibration pipeline.

Usage:
    python run_mono_calibration.py --images_dir /path/to/images --output_dir /path/to/output
"""

import argparse
import logging
import os
from pathlib import Path
from mono_calibration import MonoCalibrator

def main():
    parser = argparse.ArgumentParser(description='Run OpenCV mono camera calibration')
    parser.add_argument('--images_dir', required=True, help='Directory containing calibration images')
    parser.add_argument('--output_dir', default=None, help='Output directory for calibration results')
    parser.add_argument('--checkerboard_size', nargs=2, type=int, default=[11, 8], 
                       help='Checkerboard size (width height) in inner corners')
    parser.add_argument('--square_size', type=float, default=25.0, 
                       help='Size of checkerboard squares in mm')
    parser.add_argument('--image_extension', default='png', help='Image file extension')
    parser.add_argument('--visualize', action='store_true', default=True, help='Generate visualizations (default: True)')
    parser.add_argument('--no-visualize', action='store_true', help='Disable visualizations')
    parser.add_argument('--outlier_rejection', action='store_true', default=True, 
                       help='Perform outlier rejection')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    
    logger = logging.getLogger(__name__)
    
    # Validate input directory
    if not os.path.exists(args.images_dir):
        logger.error(f"Images directory does not exist: {args.images_dir}")
        return 1
    
    # Set up output directory
    if args.output_dir is None:
        from datetime import datetime
        timestamp = datetime.now().strftime("%d%mT%H%M%S")
        current_file = Path(__file__).resolve()
        project_root = current_file.parents[1]
        session_dir = project_root / "calibration_results" / timestamp
        args.output_dir = str(session_dir / "mono_calibration_output")
        logger.info(f"Using timestamp-based output directory: {args.output_dir}")
    
    # Create calibrator
    calibrator = MonoCalibrator(
        images_dir=args.images_dir,
        output_dir=args.output_dir,
        checkerboard_size=tuple(args.checkerboard_size),
        square_size=args.square_size,
        image_extension=args.image_extension
    )
    
    logger.info("Starting mono calibration pipeline...")
    logger.info(f"Images: {args.images_dir}")
    logger.info(f"Output directory: {calibrator.output_dir}")
    logger.info(f"Checkerboard size: {args.checkerboard_size}")
    logger.info(f"Square size: {args.square_size} mm")
    
    # Handle visualization flag
    enable_visualization = args.visualize and not args.no_visualize
    
    # Run calibration
    results = calibrator.run_calibration_pipeline(
        visualize=enable_visualization,
        perform_outlier_rejection=args.outlier_rejection
    )
    
    if results is None:
        logger.error("Calibration failed!")
        return 1
    
    # Print results summary
    logger.info("=" * 50)
    logger.info("CALIBRATION COMPLETED SUCCESSFULLY")
    logger.info("=" * 50)
    logger.info(f"Final RMS error: {results['mean_error']:.4f} pixels")
    logger.info(f"Processing time: {results['elapsed_time']:.2f} seconds")
    logger.info(f"Images used: {results['num_final_images']}/{results['num_initial_images']}")
    
    # Print quality metrics
    quality = results['quality_metrics']
    logger.info("\nQuality Metrics:")
    logger.info(f"  Corner detection rate: {quality.get('corner_detection_rate', 0):.2%}")
    logger.info(f"  Horizontal FOV: {quality.get('horizontal_fov_degrees', 0):.1f}°")
    logger.info(f"  Vertical FOV: {quality.get('vertical_fov_degrees', 0):.1f}°")
    logger.info(f"  Overall quality score: {quality.get('overall_quality_score', 0):.3f}")
    
    # Print file paths
    logger.info(f"\nCalibration files saved to: {calibrator.output_dir}")
    logger.info("Files generated:")
    for name, path in results['result_paths'].items():
        logger.info(f"  {name}: {os.path.basename(path)}")
    
    # Check for visualization files
    if enable_visualization:
        viz_html = os.path.join(calibrator.output_dir, "mono_calibration_visualization.html")
        viz_png = os.path.join(calibrator.output_dir, "mono_calibration_visualization.png")
        if os.path.exists(viz_html):
            logger.info(f"  📊 Interactive visualization: {os.path.basename(viz_html)}")
        if os.path.exists(viz_png):
            logger.info(f"  📊 Static visualization: {os.path.basename(viz_png)}")
    
    logger.info("\n✅ Mono calibration completed successfully!")
    
    return 0

if __name__ == '__main__':
    exit(main())