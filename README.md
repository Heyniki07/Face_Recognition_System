# Simple Face Recognition System

This is a simple face recognition system created as a fun project.

The project uses a small, manually collected dataset of face images from five friends. It trains a face recognition model and then uses the system’s webcam to detect and identify faces in real time.

## Features

* Manual image collection for training
* Face detection and recognition
* Real-time webcam-based identification
* Lightweight and easy to understand implementation

## Project Structure

* `dataset_train/` – Training images
* `dataset_test/` – Testing images
* `face_recognition.py` – Main face recognition script
* `diagnose.py` / `check.py` – Utility and testing scripts
* `face_labels.pkl` – Stored face labels
* `face_model.yml` – Trained face recognition model

## How It Works

1. Images are collected manually and organized into folders.
2. The model is trained using the training dataset.
3. The system accesses the webcam.
4. Detected faces are matched against the trained data and identified.

## Requirements

* Python
* OpenCV
* NumPy

Install dependencies using:

```bash
pip install opencv-python numpy
```

## How to Run

```bash
python face_recognition.py
```

## Notes

* This project is for learning and experimentation only.
* The dataset is small and not intended for production use.
* Accuracy depends on lighting conditions and image quality.

## Disclaimer

This project was created purely for fun and educational purposes.

