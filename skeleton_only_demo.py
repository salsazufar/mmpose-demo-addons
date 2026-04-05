#!/usr/bin/env python
"""Demo script for skeleton-only visualization (no background video)."""

import os
import cv2
import json_tricks as json
import mmcv
import numpy as np
import mmengine
from argparse import ArgumentParser

from mmdet.apis import inference_detector, init_detector
from mmpose.apis import inference_topdown
from mmpose.apis import init_model as init_pose_estimator
from mmpose.evaluation.functional import nms
from mmpose.structures import merge_data_samples, split_instances
from mmpose.registry import VISUALIZERS
from mmpose.utils import adapt_mmdet_pipeline

try:
    from mmdet.apis import DetInferencer
    has_mmdet = True
except (ImportError, ModuleNotFoundError):
    has_mmdet = False


def _remap_near_white_bgr(colors, threshold=250, replacement=(0, 0, 0)):
    """Replace near-white BGR palette entries (invisible on a white canvas)."""
    if colors is None or isinstance(colors, str):
        return colors
    if isinstance(colors, np.ndarray):
        out = colors.astype(np.uint8, copy=True)
        if out.ndim == 2 and out.shape[1] == 3:
            mask = np.all(out >= threshold, axis=1)
            out[mask] = replacement
        elif out.shape == (3,) and np.all(out >= threshold):
            out[:] = replacement
        return out
    if isinstance(colors, (list, tuple)):
        new_list = []
        for c in colors:
            if c is None or isinstance(c, str):
                new_list.append(c)
                continue
            arr = np.asarray(c, dtype=int).ravel()
            if arr.size == 3 and np.all(arr >= threshold):
                new_list.append(tuple(int(x) for x in replacement))
            else:
                new_list.append(c)
        return type(colors)(new_list) if isinstance(colors, tuple) else new_list
    return colors


def remap_near_white_visualizer_colors(visualizer, threshold=250,
                                       replacement_bgr=(0, 0, 0)):
    """Mutate PoseLocalVisualizer colors so near-white BGR is visible on white bg."""
    visualizer.kpt_color = _remap_near_white_bgr(
        visualizer.kpt_color, threshold, replacement_bgr)
    visualizer.link_color = _remap_near_white_bgr(
        visualizer.link_color, threshold, replacement_bgr)
    tc = getattr(visualizer, 'text_color', None)
    if tc is not None and isinstance(tc, tuple) and len(tc) == 3:
        arr = np.asarray(tc, dtype=int)
        if arr.size == 3 and np.all(arr >= threshold):
            visualizer.text_color = tuple(int(x) for x in replacement_bgr)


def process_one_image(args,
                      img,
                      detector,
                      pose_estimator,
                      visualizer=None,
                      show_interval=0):
    """Process a single image and visualize skeleton on a chosen canvas."""
    
    # Get original image dimensions
    img_h, img_w = img.shape[:2]
    
    # Bbox pipeline aligned with demo/topdown_demo_with_mmdet.py
    det_result = inference_detector(detector, img)
    pred_instance = det_result.pred_instances.cpu().numpy()
    bboxes = np.concatenate(
        (pred_instance.bboxes, pred_instance.scores[:, None]), axis=1)
    bboxes = bboxes[np.logical_and(
        pred_instance.labels == args.det_cat_id,
        pred_instance.scores > args.bbox_thr)]
    bboxes = bboxes[nms(bboxes, args.nms_thr), :4]

    # Estimate pose
    pose_results = inference_topdown(pose_estimator, img, bboxes)
    data_samples = merge_data_samples(pose_results)
    
    # Skeleton-only canvas: solid color (no person pixels) or full frame overlay
    if args.skeleton_bg == 'black':
        vis_img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    elif args.skeleton_bg == 'white':
        vis_img = np.full((img_h, img_w, 3), 255, dtype=np.uint8)
    else:  # original — overlay on full video (person stays visible)
        vis_img = img.copy()
    
    # Convert BGR to RGB for visualization
    vis_img = mmcv.bgr2rgb(vis_img)
    
    if visualizer is not None:
        visualizer.add_datasample(
            'result',
            vis_img,  # Use black canvas or original image
            data_sample=data_samples,
            draw_gt=False,
            draw_heatmap=args.draw_heatmap,
            draw_bbox=args.draw_bbox,
            show_kpt_idx=args.show_kpt_idx,
            skeleton_style=args.skeleton_style,
            show=args.show,
            wait_time=show_interval,
            kpt_thr=args.kpt_thr)
    
    return data_samples.get('pred_instances', None)


def main():
    """Visualize skeleton on a solid canvas or overlaid on the original frame."""
    parser = ArgumentParser()
    parser.add_argument('det_config', help='Config file for detection')
    parser.add_argument('det_checkpoint', help='Checkpoint file for detection')
    parser.add_argument('pose_config', help='Config file for pose')
    parser.add_argument('pose_checkpoint', help='Checkpoint file for pose')
    parser.add_argument(
        '--input', type=str, default='', help='Video path or webcam')
    parser.add_argument(
        '--show',
        action='store_true',
        default=False,
        help='Whether to show img')
    parser.add_argument(
        '--output-root',
        type=str,
        default='',
        help='Root of the output video file. '
        'Default not saving the visualization video.')
    parser.add_argument(
        '--save-predictions',
        action='store_true',
        default=False,
        help='Whether to save predicted results')
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
    parser.add_argument(
        '--bbox-thr',
        type=float,
        default=0.3,
        help='Bounding box score threshold')
    parser.add_argument(
        '--det-cat-id',
        type=int,
        default=0,
        help='Detector class id to keep (default 0 = person for COCO-style detectors)')
    parser.add_argument(
        '--nms-thr',
        type=float,
        default=0.3,
        help='IoU threshold for bbox NMS before pose (same as topdown_demo_with_mmdet)')
    parser.add_argument(
        '--kpt-thr',
        type=float,
        default=0.3,
        help='Visualizing keypoint thresholds')
    parser.add_argument(
        '--draw-heatmap',
        action='store_true',
        default=False,
        help='Draw heatmap predicted by the model')
    parser.add_argument(
        '--show-kpt-idx',
        action='store_true',
        default=False,
        help='Whether to show the index of keypoints')
    parser.add_argument(
        '--skeleton-style',
        default='mmpose',
        type=str,
        choices=['mmpose', 'openpose'],
        help='Skeleton style selection')
    parser.add_argument(
        '--radius',
        type=int,
        default=5,
        help='Keypoint radius for visualization')
    parser.add_argument(
        '--thickness',
        type=int,
        default=2,
        help='Link thickness for visualization')
    parser.add_argument(
        '--show-interval', type=int, default=0, help='Sleep seconds per frame')
    parser.add_argument(
        '--alpha', type=float, default=1.0, help='The transparency of skeleton')
    parser.add_argument(
        '--draw-bbox', action='store_true', help='Draw bboxes of instances')
    _bg = parser.add_mutually_exclusive_group()
    _bg.add_argument(
        '--black-background',
        dest='skeleton_bg',
        action='store_const',
        const='black',
        help='Skeleton only on black canvas (default)')
    _bg.add_argument(
        '--white-background',
        dest='skeleton_bg',
        action='store_const',
        const='white',
        help='Skeleton only on white canvas (no person texture)')
    _bg.add_argument(
        '--original-background',
        dest='skeleton_bg',
        action='store_const',
        const='original',
        help='Overlay skeleton on the full video frame (person visible)')
    parser.set_defaults(skeleton_bg='black')
    parser.add_argument(
        '--near-white-bgr-threshold',
        type=int,
        default=250,
        metavar='T',
        help='With --white-background: keypoint/link colors whose BGR channels '
        'are all >= T are replaced with black (default 250).')
    parser.add_argument(
        '--keep-near-white-colors',
        action='store_true',
        help='Do not replace near-white keypoint/link colors (for white canvas).')
    parser.add_argument(
        '--near-white-replacement-bgr',
        type=int,
        nargs=3,
        default=None,
        metavar=('B', 'G', 'R'),
        help='BGR replacement for near-white palette entries (default 0 0 0).')

    args = parser.parse_args()

    assert args.show or (args.output_root != '')
    assert args.input != ''
    assert args.det_config is not None
    assert args.det_checkpoint is not None

    output_file = None
    if args.output_root:
        mmengine.mkdir_or_exist(args.output_root)
        output_file = os.path.join(args.output_root,
                                   os.path.basename(args.input))
        if args.input == 'webcam':
            output_file += '.mp4'

    if args.save_predictions:
        assert args.output_root != ''
        args.pred_save_path = f'{args.output_root}/results_' \
            f'{os.path.splitext(os.path.basename(args.input))[0]}.json'

    # Build detector
    detector = init_detector(
        args.det_config, args.det_checkpoint, device=args.device)
    detector.cfg = adapt_mmdet_pipeline(detector.cfg)

    # Build pose estimator
    pose_estimator = init_pose_estimator(
        args.pose_config,
        args.pose_checkpoint,
        device=args.device,
        cfg_options=dict(
            model=dict(test_cfg=dict(output_heatmaps=args.draw_heatmap))))

    # Build visualizer
    pose_estimator.cfg.visualizer.radius = args.radius
    pose_estimator.cfg.visualizer.alpha = args.alpha
    pose_estimator.cfg.visualizer.line_width = args.thickness

    visualizer = VISUALIZERS.build(pose_estimator.cfg.visualizer)
    visualizer.set_dataset_meta(
        pose_estimator.dataset_meta, skeleton_style=args.skeleton_style)
    if (args.skeleton_bg == 'white' and not args.keep_near_white_colors):
        repl = tuple(args.near_white_replacement_bgr) if (
            args.near_white_replacement_bgr is not None) else (0, 0, 0)
        remap_near_white_visualizer_colors(
            visualizer,
            threshold=args.near_white_bgr_threshold,
            replacement_bgr=repl)

    # Process video
    if args.input == 'webcam':
        input_type = 'webcam'
        video = cv2.VideoCapture(0)
    else:
        input_type = 'video'
        video = cv2.VideoCapture(args.input)

    assert video.isOpened(), f'Failed to load video: {args.input}'

    fps = video.get(cv2.CAP_PROP_FPS)
    frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if output_file is not None:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        videoWriter = cv2.VideoWriter(
            output_file, fourcc, fps, (frame_width, frame_height))

    pred_instances_list = []
    frame_idx = 0

    while video.isOpened():
        success, frame = video.read()
        frame_idx += 1

        if not success:
            break

        # Inference
        pred_instances = process_one_image(
            args, frame, detector, pose_estimator, visualizer,
            0.001 if input_type == 'webcam' else args.show_interval)

        if pred_instances_list is not None:
            pred_instances_list.append(
                dict(
                    frame_id=frame_idx,
                    instances=split_instances(pred_instances)))

        # Get visualization result
        vis_frame = visualizer.get_image()

        if output_file is not None:
            videoWriter.write(vis_frame)

        if args.show:
            cv2.imshow('Skeleton Visualization', vis_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # Release resources
    video.release()
    if output_file is not None:
        videoWriter.release()
    if args.show:
        cv2.destroyAllWindows()

    # Save predictions
    if args.save_predictions:
        with open(args.pred_save_path, 'w') as f:
            json.dump(
                dict(
                    meta_info=pose_estimator.dataset_meta,
                    instance_info=pred_instances_list),
                f,
                indent='\t')
        print(f'Predictions saved to {args.pred_save_path}')

    if output_file is not None:
        print(f'Output video saved to {output_file}')


if __name__ == '__main__':
    main()

