# Welding Image Processing and Analysis

This project focuses on weld pool detection and analysis using image processing techniques and experimental welding data.

## Objective
The main goal is to isolate the weld pool from welding video frames in order to analyze its geometry and behavior.

## Methods Used
- Grayscale transformation
- Gaussian Blur
- Intensity filtering
- Negative transformation
- Thresholding (binary inverse)

## Data
The project uses:
- Video frames extracted from welding experiments
- Experimental tables containing process parameters such as time and current

## Current Progress
The weld pool can be isolated in processed images, although the original video quality still limits accurate measurement. Future work will focus on improving image quality and testing better camera sources.

## Project Structure
- `scripts/`: Python scripts for image and data processing
- `output/`: extracted frames
- `grayscale/`, `blur/`, `negative_blur/`, `threshold_negative_blur/`: processed results
- `tablas2/`: welding data tables
- `videos/`: original experiment videos