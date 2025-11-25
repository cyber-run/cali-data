#!/usr/bin/env python3
"""
OpenCV Stereo Calibration Runner

This script runs the complete stereo calibration pipeline and generates
the JSON files needed by the tracking system.

Usage:
    python run_calibration.py --left_dir /path/to/left/images --right_dir /path/to/right/images --output_dir /path/to/output
"""

import argparse
import logging
import os
from pathlib import Path
from stereo_calibration import StereoCalibrator

def main():
    parser = argparse.ArgumentParser(description='Run OpenCV stereo camera calibration')
    parser.add_argument('--left_dir', required=True, help='Directory containing left camera images')
    parser.add_argument('--right_dir', required=True, help='Directory containing right camera images')
    parser.add_argument('--output_dir', default=None, help='Output directory for calibration results (defaults to static/calibration/[timestamp])')
    parser.add_argument('--checkerboard_size', nargs=2, type=int, default=[9, 6], 
                       help='Checkerboard size (width height) in inner corners')
    parser.add_argument('--square_size', type=float, default=25.0, 
                       help='Size of checkerboard squares in mm')
    parser.add_argument('--image_extension', default='png', help='Image file extension')
    parser.add_argument('--visualize', action='store_true', help='Generate visualizations')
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
    
    # Validate input directories
    if not os.path.exists(args.left_dir):
        logger.error(f"Left images directory does not exist: {args.left_dir}")
        return 1
        
    if not os.path.exists(args.right_dir):
        logger.error(f"Right images directory does not exist: {args.right_dir}")
        return 1
    
    # Set up output directory with timestamp if not specified
    if args.output_dir is None:
        from datetime import datetime
        timestamp = datetime.now().strftime("%d%mT%H%M%S")
        
        # Get project root (assuming we're in src/calib/)
        current_file = Path(__file__).resolve()
        project_root = current_file.parents[2]  # Go up 2 levels: calib -> src -> project_root
        
        # Create timestamp-based session directory
        session_dir = project_root / "static" / "calibration" / timestamp
        args.output_dir = str(session_dir / "calibration_output")
        
        logger.info(f"Using timestamp-based output directory: {args.output_dir}")
    
    # Create calibrator
    calibrator = StereoCalibrator(
        left_images_dir=args.left_dir,
        right_images_dir=args.right_dir,
        output_dir=args.output_dir,
        checkerboard_size=tuple(args.checkerboard_size),
        square_size=args.square_size,
        image_extension=args.image_extension
    )
    
    logger.info("Starting stereo calibration pipeline...")
    logger.info(f"Left images: {args.left_dir}")
    logger.info(f"Right images: {args.right_dir}")
    logger.info(f"Output directory: {calibrator.output_dir}")
    logger.info(f"Checkerboard size: {args.checkerboard_size}")
    logger.info(f"Square size: {args.square_size} mm")
    
    # Run calibration
    results = calibrator.run_calibration_pipeline(
        visualize=args.visualize,
        perform_outlier_rejection=args.outlier_rejection
    )
    
    if results is None:
        logger.error("Calibration failed!")
        return 1
    
    # Print results summary
    logger.info("=" * 50)
    logger.info("CALIBRATION COMPLETED SUCCESSFULLY")
    logger.info("=" * 50)
    logger.info(f"Final stereo RMS error: {results['mean_error']:.4f} pixels")
    logger.info(f"Processing time: {results['elapsed_time']:.2f} seconds")
    logger.info(f"Image pairs used: {results['num_final_pairs']}/{results['num_initial_pairs']}")
    
    # Print quality metrics
    quality = results['quality_metrics']
    logger.info("\nQuality Metrics:")
    logger.info(f"  Corner detection rate: {quality.get('corner_detection_rate', 0):.2%}")
    logger.info(f"  ROI overlap: {quality.get('roi_overlap_percentage', 0):.1f}%")
    logger.info(f"  Baseline: {quality.get('baseline_mm', 0):.1f} mm")
    logger.info(f"  Horizontal FOV: {quality.get('horizontal_fov_degrees', 0):.1f}°")
    logger.info(f"  Overall quality score: {quality.get('overall_quality_score', 0):.3f}")
    
    # Print file paths
    logger.info(f"\nCalibration files saved to: {calibrator.output_dir}")
    logger.info("Files generated:")
    for name, path in results['result_paths'].items():
        logger.info(f"  {name}: {os.path.basename(path)}")
    
    logger.info("\n✅ Calibration data is ready for use with the tracking system!")
    logger.info("The tracking system will automatically use this newest calibration data.")
    
    return 0

if __name__ == '__main__':
    exit(main()) 