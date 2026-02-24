import os
import argparse
import imageio.v2 as imageio
import cv2
import numpy as np
import torch

from bridgedepth.bridgedepth import BridgeDepth
from bridgedepth.utils.logger import setup_logger
from bridgedepth.utils import visualization


def get_args_parser():
    parser = argparse.ArgumentParser(description='BridgeDepth Inference Script')
    parser.add_argument('--config-file', type=str, default=None,
                        help='Deprecated and ignored. Kept only for backward compatibility.')
    parser.add_argument('--from-pretrained', type=str, required=True,
                        help='Path to pretrained checkpoint (.pth file)')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory to save results')
    parser.add_argument('--input', nargs=2, type=str, required=True,
                        help='Input stereo image pair: left.png right.png')
    parser.add_argument('--colormap', type=str, default='turbo',
                        choices=['turbo', 'kitti', 'jet', 'viridis', 'plasma'],
                        help='Colormap for disparity visualization')
    parser.add_argument('--enhance', action='store_true', default=False,
                        help='Enhance disparity visualization contrast')
    return parser


def main():
    args = get_args_parser().parse_args()
    
    # Setup logger
    logger = setup_logger(name="bridgedepth")
    logger.info("Arguments: " + str(args))
    if args.config_file:
        logger.warning("--config-file is ignored. Model config is loaded from --from-pretrained.")
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Load model
    logger.info(f"Loading model from: {args.from_pretrained}")
    model = BridgeDepth.from_pretrained(args.from_pretrained)
    model = model.to(torch.device("cuda"))
    model.eval()
    logger.info("Model loaded successfully")
    
    # Load input images
    left_path, right_path = args.input
    logger.info(f"Loading images:")
    logger.info(f"  Left:  {left_path}")
    logger.info(f"  Right: {right_path}")
    
    img1_original = imageio.imread(left_path)
    img2_original = imageio.imread(right_path)
    H_orig, W_orig = img1_original.shape[:2]
    logger.info(f"Original image size: {H_orig}x{W_orig}")
    
    # Resize to 640x480 for inference
    target_w, target_h = 640, 480
    img1 = cv2.resize(img1_original, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    img2 = cv2.resize(img2_original, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    logger.info(f"Resized to: {target_h}x{target_w} for inference")
    
    # Prepare input for the model
    sample = {
        'img1': torch.as_tensor(img1).cuda().float()[None].permute(0, 3, 1, 2),
        'img2': torch.as_tensor(img2).cuda().float()[None].permute(0, 3, 1, 2),
    }
    
    # Run inference
    logger.info("Running inference...")
    with torch.no_grad():
        results_dict = model(sample)
    
    # Extract disparity prediction
    disp_resized = results_dict['disp_pred'].clamp_min(1e-3).cpu().numpy().reshape(target_h, target_w)
    logger.info(f"Disparity range (resized): [{disp_resized.min():.2f}, {disp_resized.max():.2f}]")
    
    # Resize disparity back to original size
    # Scale disparity values proportionally
    scale_x = W_orig / target_w
    scale_y = H_orig / target_h
    disp = cv2.resize(disp_resized, (W_orig, H_orig), interpolation=cv2.INTER_LINEAR) * scale_x
    logger.info(f"Disparity restored to original size: {H_orig}x{W_orig}")
    logger.info(f"Disparity range (original): [{disp.min():.2f}, {disp.max():.2f}]")
    
    # Create visualization using original image
    logger.info("Creating disparity visualization...")
    viz = visualization.Visualizer(img1_original)
    
    # Map colormap string to OpenCV colormap if needed
    colormap = args.colormap
    if colormap == 'turbo':
        cv_colormap = cv2.COLORMAP_TURBO
    elif colormap == 'jet':
        cv_colormap = cv2.COLORMAP_JET
    elif colormap == 'viridis':
        cv_colormap = cv2.COLORMAP_VIRIDIS
    elif colormap == 'plasma':
        cv_colormap = cv2.COLORMAP_PLASMA
    else:
        # Use string colormaps like 'kitti' directly
        cv_colormap = colormap
    
    vis_output = viz.draw_disparity(disp, colormap=cv_colormap, enhance=args.enhance)
    vis_image = vis_output.get_image()
    
    # Save the disparity visualization (overlayed on left image)
    output_path = os.path.join(args.output, 'disparity_visualization.png')
    imageio.imwrite(output_path, vis_image)
    logger.info(f"Disparity visualization saved to: {output_path}")
    
    # Also save raw disparity as numpy array
    disp_raw_path = os.path.join(args.output, 'disparity_raw.npy')
    np.save(disp_raw_path, disp)
    logger.info(f"Raw disparity saved to: {disp_raw_path}")
    
    # Save side-by-side comparison (using original image)
    vis_comparison = np.concatenate([img1_original, vis_image], axis=1)
    comparison_path = os.path.join(args.output, 'disparity_comparison.png')
    imageio.imwrite(comparison_path, vis_comparison)
    logger.info(f"Side-by-side comparison saved to: {comparison_path}")
    
    logger.info("Inference complete!")


if __name__ == '__main__':
    main()

