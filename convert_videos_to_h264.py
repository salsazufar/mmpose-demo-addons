#!/usr/bin/env python
"""Batch convert videos to H.264 codec for better compatibility."""

import os
import glob
import argparse
import subprocess
from pathlib import Path

# Get script directory and set paths to local ffmpeg binaries
SCRIPT_DIR = Path(__file__).parent.parent
FFMPEG_BIN = str(SCRIPT_DIR / 'bin' / 'ffmpeg')
FFPROBE_BIN = str(SCRIPT_DIR / 'bin' / 'ffprobe')

# Fallback to system binaries if local ones don't exist
if not os.path.exists(FFMPEG_BIN):
    FFMPEG_BIN = 'ffmpeg'
if not os.path.exists(FFPROBE_BIN):
    FFPROBE_BIN = 'ffprobe'


def get_video_codec(video_path):
    """Get the codec of a video file."""
    cmd = [
        FFPROBE_BIN, '-v', 'error',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        video_path
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        return result.stdout.strip()
    except Exception as e:
        print(f"Warning: Could not detect codec for {video_path}: {e}")
        return None


def convert_video(input_path, output_path, crf=23, preset='medium', overwrite=False):
    """Convert a video to H.264 codec."""
    
    if os.path.exists(output_path) and not overwrite:
        print(f"⊘ Skipping (already exists): {os.path.basename(output_path)}")
        return True
    
    cmd = [
        FFMPEG_BIN,
        '-i', input_path,
        '-c:v', 'libx264',
        '-crf', str(crf),
        '-preset', preset,
        '-c:a', 'aac',
        '-b:a', '128k',
        '-movflags', '+faststart',
        '-y' if overwrite else '-n',
        output_path
    ]
    
    print(f'\nConverting: {os.path.basename(input_path)}')
    print(f'Output: {output_path}')
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        # Check output file size
        input_size = os.path.getsize(input_path) / (1024*1024)  # MB
        output_size = os.path.getsize(output_path) / (1024*1024)  # MB
        print(f'✓ Converted: {input_size:.1f}MB → {output_size:.1f}MB')
        return True
    else:
        print(f'✗ Failed to convert: {input_path}')
        if result.stderr:
            print(f'Error: {result.stderr[-500:]}')  # Last 500 chars of error
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Batch convert videos to H.264 codec for compatibility')
    
    parser.add_argument('input_dir', help='Directory containing video files')
    parser.add_argument('--output-dir', default=None,
                       help='Output directory (default: same as input with _h264 suffix)')
    parser.add_argument('--pattern', default='*.mp4',
                       help='Video file pattern (default: *.mp4)')
    parser.add_argument('--crf', type=int, default=23,
                       help='Quality (0-51, lower=better quality, default: 23)')
    parser.add_argument('--preset', default='medium',
                       choices=['ultrafast', 'superfast', 'veryfast', 'faster', 
                               'fast', 'medium', 'slow', 'slower', 'veryslow'],
                       help='Encoding speed preset (default: medium)')
    parser.add_argument('--suffix', default='_h264',
                       help='Suffix for output files (default: _h264)')
    parser.add_argument('--replace', action='store_true',
                       help='Replace original files (CAUTION: deletes originals)')
    parser.add_argument('--overwrite', action='store_true',
                       help='Overwrite existing output files')
    parser.add_argument('--check-codec', action='store_true',
                       help='Check codec and only convert non-h264 videos')
    
    args = parser.parse_args()
    
    # Find all video files
    video_pattern = os.path.join(args.input_dir, args.pattern)
    video_files = sorted(glob.glob(video_pattern))
    
    if not video_files:
        print(f'No video files found matching: {video_pattern}')
        return
    
    print(f'\nFound {len(video_files)} video(s)')
    
    # Determine output directory
    if args.replace:
        output_dir = args.input_dir
        suffix = ''
    else:
        output_dir = args.output_dir if args.output_dir else args.input_dir
        suffix = args.suffix
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Process each video
    success_count = 0
    skipped_count = 0
    failed_videos = []
    
    print(f'\n{"="*60}')
    print(f'Starting conversion...')
    print(f'{"="*60}')
    
    for i, video_file in enumerate(video_files, 1):
        print(f'\n[{i}/{len(video_files)}]', end=' ')
        
        # Check codec if requested
        if args.check_codec:
            codec = get_video_codec(video_file)
            if codec in ['h264', 'avc']:
                print(f'⊘ Skipping (already H.264): {os.path.basename(video_file)}')
                skipped_count += 1
                continue
            else:
                print(f'Codec: {codec}', end=' → ')
        
        # Determine output path
        video_stem = Path(video_file).stem
        video_ext = Path(video_file).suffix
        
        if args.replace:
            # Use temporary file, then replace
            output_path = os.path.join(output_dir, f'{video_stem}_temp{video_ext}')
        else:
            output_path = os.path.join(output_dir, f'{video_stem}{suffix}{video_ext}')
        
        # Convert
        success = convert_video(video_file, output_path, args.crf, args.preset, args.overwrite)
        
        if success:
            if args.replace:
                # Replace original with converted file
                os.remove(video_file)
                os.rename(output_path, video_file)
                print(f'✓ Replaced: {video_file}')
            success_count += 1
        else:
            failed_videos.append(video_file)
            if args.replace and os.path.exists(output_path):
                os.remove(output_path)  # Clean up temp file
    
    # Print summary
    print(f'\n{"="*60}')
    print(f'SUMMARY')
    print(f'{"="*60}')
    print(f'Total videos: {len(video_files)}')
    print(f'Successfully converted: {success_count}')
    print(f'Skipped: {skipped_count}')
    print(f'Failed: {len(failed_videos)}')
    
    if failed_videos:
        print(f'\nFailed videos:')
        for vf in failed_videos:
            print(f'  - {os.path.basename(vf)}')
    
    if not args.replace:
        print(f'\nConverted videos saved in: {output_dir}')
    print(f'{"="*60}\n')


if __name__ == '__main__':
    main()

