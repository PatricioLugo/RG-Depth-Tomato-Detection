# RG-Depth Channel Fusion Training Methodology for Tomato Detection using YOLO26
The present repository consists of a complete pipeline to perform tomato detection using YOLO26, applying depth-masking to facilitate labeling and introducing RD-Depth images into the deep learning model.

## Overview
This project surges as an alternative to regular RGB-based model training, introducing depth as an input channel by replacing the 'Blue' channel in standard color images. As the objective is to improve real-time agricultural detection, the YOLO26 architecture was used for its efficiency and lightweightness.

## Project Structure
```
├── Train_yolo26.ipynb         # Notebook for training a custom YOLO26 model
├── rgbd_visualize.py          # Script to visualize the Oak-D Pro's image capturing and ensure its proper functioning
├── rgbd_recording.py          # Script to record RGB frames and their corresponding aligened depth maps
├── rgb_mask.py                # Script to eliminate the background from the RGB frames using the depth information captured
├── rgbd_test.py               # Script to convert RGB frames into RG-D frames
├── Reconstruction.ipynb       # Notebook for reconstructing a RGB dataset given a depth-masked dataset (copying labels)
├── RG-Depth_yolo26m.pt        # Trained YOLO26 medium-sized model with RG-Depth dataset
├── requirements.txt           # Python dependencies
```

## Installation
### Clone repository
```
git clone https://github.com/PatricioLugo/RG-Depth-Tomato-Detection.git
cd RG-Depth-Tomato-Detection
```
### Create virtual environment and add dependencies
```
python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```
