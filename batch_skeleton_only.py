#!/usr/bin/env python
"""Batch process multiple videos with skeleton visualization (solid or video background)."""

import os
import glob
import argparse
import subprocess
from pathlib import Path


def process_video(video_path, detector_config, detector_checkpoint, 
                  pose_config, pose_checkpoint, output_dir, device='cuda:0',
                  radius=5, thickness=2, kpt_thr=0.3, save_predictions=False,
                  draw_bbox=False, skeleton_bg='black', det_cat_id=0,
                  nms_thr=0.3):
    """Process a single video with skeleton-only visualization."""
    
    video_name = Path(video_path).stem  # Get filename without extension
    
    bg_flag = {
        'black': '--black-background',
        'white': '--white-background',
        'original': '--original-background',
    }[skeleton_bg]
    
    cmd = [
        'python', 'demo/skeleton_only_demo.py',
        detector_config,
        detector_checkpoint,
        pose_config,
        pose_checkpoint,
        '--input', video_path,
        '--output-root', output_dir,
        '--device', device,
        '--radius', str(radius),
        '--thickness', str(thickness),
        '--kpt-thr', str(kpt_thr),
        '--det-cat-id', str(det_cat_id),
        '--nms-thr', str(nms_thr),
        bg_flag,
    ]
    
    if save_predictions:
        cmd.append('--save-predictions')
    
    if draw_bbox:
        cmd.append('--draw-bbox')
    
    print(f'\n{"="*60}')
    print(f'Processing: {video_path}')
    print(f'Output video: {output_dir}/{video_name}.mp4')
    if save_predictions:
        print(f'Output JSON: {output_dir}/results_{video_name}.json')
    print(f'{"="*60}\n')
    
    # Run the command
    result = subprocess.run(cmd, cwd=os.getcwd())
    
    if result.returncode == 0:
        print(f'✓ Successfully processed: {video_path}')
        return True
    else:
        print(f'✗ Failed to process: {video_path}')
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Batch process videos with skeleton-only visualization')
    
    parser.add_argument('input_dir', help='Directory containing video files')
    parser.add_argument('--output-dir', default='vis_results/batch_skeleton',
                       help='Output directory for all results')
    parser.add_argument('--pattern', default='*.mp4',
                       help='Video file pattern (default: *.mp4)')
    parser.add_argument('--device', default='cuda:0',
                       help='Device to use (cuda:0, cuda:1, cpu, etc.)')
    parser.add_argument('--radius', type=int, default=5,
                       help='Keypoint radius for visualization (default: 5)')
    parser.add_argument('--thickness', type=int, default=2,
                       help='Link thickness for visualization (default: 2)')
    parser.add_argument('--kpt-thr', type=float, default=0.3,
                       help='Keypoint confidence threshold (default: 0.3)')
    parser.add_argument('--save-predictions', action='store_true',
                       help='Save JSON predictions')
    parser.add_argument('--draw-bbox', action='store_true',
                       help='Draw bounding boxes around detected persons')
    parser.add_argument(
        '--skeleton-bg',
        choices=['black', 'white', 'original'],
        default='black',
        help='black/white = skeleton only on solid canvas; original = overlay on video')
    parser.add_argument('--det-cat-id', type=int, default=0,
                        help='Detector class id (default 0, person)')
    parser.add_argument('--nms-thr', type=float, default=0.3,
                        help='BBox NMS IoU threshold before pose')
    
    # Model configs
    parser.add_argument('--detector-config',
                       default='demo/mmdetection_cfg/rtmdet_m_640-8xb32_coco-person.py',
                       help='Detector config file')
    parser.add_argument('--detector-checkpoint',
                       default='https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth',
                       help='Detector checkpoint')
    parser.add_argument('--pose-config',
                       default='configs/wholebody_2d_keypoint/rtmpose/coco-wholebody/rtmpose-m_8xb64-270e_coco-wholebody-256x192.py',
                       help='Pose config file')
    parser.add_argument('--pose-checkpoint',
                       default='https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-coco-wholebody_pt-aic-coco_270e-256x192-cd5e845c_20230123.pth',
                       help='Pose checkpoint')
    
    args = parser.parse_args()
    
    # Find all video files
    video_pattern = os.path.join(args.input_dir, args.pattern)
    video_files = sorted(glob.glob(video_pattern))
    
    if not video_files:
        print(f'No video files found matching: {video_pattern}')
        return
    
    print(f'\nFound {len(video_files)} video(s) to process:')
    for i, vf in enumerate(video_files, 1):
        print(f'  {i}. {os.path.basename(vf)}')
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Process each video
    success_count = 0
    failed_videos = []
    
    for i, video_file in enumerate(video_files, 1):
        print(f'\n[{i}/{len(video_files)}] Processing video...')
        
        success = process_video(
            video_file,
            args.detector_config,
            args.detector_checkpoint,
            args.pose_config,
            args.pose_checkpoint,
            args.output_dir,
            args.device,
            args.radius,
            args.thickness,
            args.kpt_thr,
            args.save_predictions,
            args.draw_bbox,
            skeleton_bg=args.skeleton_bg,
            det_cat_id=args.det_cat_id,
            nms_thr=args.nms_thr,
        )
        
        if success:
            success_count += 1
        else:
            failed_videos.append(video_file)
    
    # Print summary
    print(f'\n{"="*60}')
    print(f'SUMMARY')
    print(f'{"="*60}')
    print(f'Total videos: {len(video_files)}')
    print(f'Successfully processed: {success_count}')
    print(f'Failed: {len(failed_videos)}')
    
    if failed_videos:
        print(f'\nFailed videos:')
        for vf in failed_videos:
            print(f'  - {os.path.basename(vf)}')
    
    print(f'\nResults saved in: {args.output_dir}')
    print(f'{"="*60}\n')


if __name__ == '__main__':
    main()

