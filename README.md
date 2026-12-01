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

---

## Usage

### Train a model
To train a YOLO model, use the notebook provided:
```
Train_yolo26.ipynb
```
**Note:** To run the notebook one must get a RoboFlow API key, as to retrieve the constructed dataset.

### Record new data
To record new data, simply run the `rgbd_recording.py` script. Make sure that the computer that the script runs on is connected to the Oak-D Pro camera via usb:
```
python rgbd_recording.py
```
This will capture RGB and depth frames, as well as create a metadata csv file to ensure proper execution.
When the desired recording is done, pess `ctrl+c` to terminate the program.
This will create files with the following structure:
```
├── row*/
│   ├── rgb               # rgb frames folder
│   │   ├── rgb_000000.jpg
│   │   ├── rgb_000001.jpg
│   │   ├── ...
│   ├── depth             # depth frames folder
│   │   ├── depth_000000.png
│   │   ├── depth_000001.png
│   │   ├── ...
│   ├── timestamps.csv    # Metadata file  
```
**Note:** If you intend to capture several rows or make different recordings, make sure to name the rgb and depth files differently, as to avoid duplicates.

### Label new data
To ensure proper labeling and avoid mistakes, it is recommended to apply depth thresholding to the captured images. To do this, run `rgb_mask.py`:
```
python rgb_mask.py
```

After labeling, use the `Reconstruction.ipynb` notebook to create a non-masked dataset of RGB frames. After creating the RGB dataset, use the `rgbd_test.py` script to convert the images into a RG-Depth format.

## Model

The model in this repository is a YOLO26 medium-sized detector, fine-tuned to detect tomatoes in greenhouses; `RG-Depth_yolo26m.pt" was trained with RG-Depth images.

## Datasets
Alternatively, identically structured datasets are available for depth-masked images, RGB images, and RG-Depth images:

Masked: https://huggingface.co/datasets/plugo/Tomato-Detection-Depth-Masked

RGB: https://huggingface.co/datasets/plugo/Tomato-Detection-RGB

RG-Depth: https://huggingface.co/datasets/plugo/Tomato-Detection-RG-Depth

**Note:** While the datasets were uploaded to the HuggingFace platform, the labeling was performed in RoboFlow, therefore the original depth-masked dataset is available at https://universe.roboflow.com/enrico-mendez-research-s9yeb/tomato-detection-bilho (Both the Roboflow and HuggingFace datasets are identical, this was done for practical purposes)
