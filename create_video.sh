#!/bin/bash

# Usage:
#   ./create_video.sh <capture_directory> [frames_subdir_or_dir] [output_name]
#
# Examples:
#   ./create_video.sh capture_20251212_140038
#   ./create_video.sh capture_20251212_140038 fire_composite_py/draft_f000000_to_000029 output_fire.mp4

if [ -z "$1" ]; then
    echo "Usage: $0 <capture_directory> [frames_subdir_or_dir] [output_name]"
    exit 1
fi

CAPTURE_DIR="$1"
FRAMES_DIR_ARG="${2:-rgb}"

if [[ "$FRAMES_DIR_ARG" = /* ]]; then
    FRAMES_DIR="$FRAMES_DIR_ARG"
else
    FRAMES_DIR="$CAPTURE_DIR/$FRAMES_DIR_ARG"
fi

OUTPUT_NAME="${3:-output.mp4}"
OUTPUT="$CAPTURE_DIR/$OUTPUT_NAME"

if [ ! -d "$FRAMES_DIR" ]; then
    echo "Error: Frames directory not found at $FRAMES_DIR"
    exit 1
fi

ffmpeg -framerate 60 -i "$FRAMES_DIR/frame_%06d.png" -c:v libx264 -crf 18 -pix_fmt yuv420p "$OUTPUT"

echo "Video saved to: $OUTPUT"
