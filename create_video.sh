#!/bin/bash

# Usage: ./create_video.sh /path/to/capture_folder

if [ -z "$1" ]; then
    echo "Usage: $0 <capture_directory>"
    exit 1
fi

CAPTURE_DIR="$1"
RGB_DIR="$CAPTURE_DIR/rgb"
OUTPUT="$CAPTURE_DIR/output.mp4"

if [ ! -d "$RGB_DIR" ]; then
    echo "Error: RGB directory not found at $RGB_DIR"
    exit 1
fi

ffmpeg -framerate 60 -i "$RGB_DIR/frame_%06d.png" -c:v libx264 -crf 18 -pix_fmt yuv420p "$OUTPUT"

echo "Video saved to: $OUTPUT"

