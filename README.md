# AI Fitness Trainer

Computer vision project for exercise tracking and form analysis using pose estimation and machine learning.

## Features
- Real-time pose tracking using MediaPipe and OpenCV.
- Rule-based analysis for biceps curls and squats.
- Streamlit interface supporting webcam and uploaded videos.
- Separate machine learning pipeline for exercise-form classification.
- Experiments with Random Forest, CNN, RNN, LSTM, GRU, and Transformer models.

## Installation
pip install -r requirements.txt
streamlit run streamapp.py

## Evaluation
Random Forest final held-out test results:
- Test videos: 60
- Test subjects: 5
- Accuracy: 58.33%
- Macro F1: 58.23%

These metrics describe the Random Forest classifier, not the separate rule-based application.

## Technologies
Python, OpenCV, MediaPipe, NumPy, Pandas, Scikit-learn, PyTorch, Streamlit, Matplotlib.

## Limitations
- Real-time exercise analysis currently supports biceps curls and squats.
- Classifier performance requires improvement.
- Raw datasets and personal test footage are excluded.
