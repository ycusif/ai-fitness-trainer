# AI Fitness Trainer

A computer vision and machine learning project for fitness exercise analysis, pose-based movement assessment, and exercise-form classification.

## Overview

The project explores two complementary approaches to exercise analysis:

1. A real-time, rule-based application that uses human pose estimation to track exercise movements and provide feedback.
2. A machine learning research pipeline that extracts pose-based features and investigates the classification of exercise execution as Good or Bad.

These are separate components in the current implementation. The trained classification models are not yet integrated into the real-time Streamlit application.

## 1. Real-Time Exercise Analysis

The application uses MediaPipe Pose to detect body landmarks and OpenCV to process video frames.

Implemented exercises:
- Biceps curls: joint-angle analysis, repetition tracking, and movement feedback.
- Squats: joint-angle analysis, repetition tracking, and form feedback.

The Streamlit interface in streamapp.py supports webcam input and uploaded videos.

### Run the application

`ash
pip install -r requirements.txt
streamlit run streamapp.py
`",
",


The separate ML pipeline uses pose-derived features to classify exercise form.

### Feature extraction

The extracted features include:
- Elbow, knee, and hip angles.
- Torso angles.
- Angle statistics, including means, minima, maxima, and ranges.
- Clip duration and movement speed.
- Exercise category and camera viewpoint.

### Models explored

- Random Forest baseline.
- Convolutional Neural Network (CNN).
- Recurrent Neural Network (RNN).
- Long Short-Term Memory (LSTM).
- Gated Recurrent Unit (GRU).
- Transformer.

The repository includes scripts for dataset preparation, feature extraction, training, evaluation, prediction, model comparison, and error analysis.

## 3. Dataset

The accompanying dataset documentation describes a multi-view fitness exercise video dataset with:

- 26 subjects.
- 7 exercise categories: Abs, Back, Bicep Curl, Push-up, Shoulder, Squat, and Tricep.
- 2 exercise-quality labels: Good and Bad.
- 3 camera viewpoints: Front, Side, and Diagonal.
- MP4 video format.

The documented dataset provides subject-wise, exercise-wise, and exercise-quality folder organizations. Its naming convention is subject_<ID>_<exercise>_<quality>_<view>.mp4.

**Dataset availability:** The raw video dataset is not included in this GitHub repository. The dataset documentation describes the source data used by the project; it does not mean the videos are distributed here.

## 4. Random Forest Evaluation

The Random Forest classifier was evaluated on a final held-out test set using a subject-independent split.

| Metric | Result |
|---|---:|
| Test videos | 60 |
| Test subjects | 5 |
| Good-form samples | 30 |
| Bad-form samples | 30 |
| Accuracy | 58.33% |
| Macro Precision | 58.42% |
| Macro Recall | 58.33% |
| Macro F1-score | 58.23% |

The results indicate that classification performance is still limited. Generalization to unseen subjects remains an important area for improvement.

The evaluation results and confusion matrix are available under esults/test_evaluation/. Additional analysis is available under esults/error_analysis/.

These metrics apply only to the Random Forest classifier and should not be interpreted as the performance of the rule-based real-time application.

## 5. Repository Structure

`	ext
AI-Fitness-Trainer/
├── exercises/
│   ├── biceps.py
│   └── squat.py
├── ml/
│   ├── baseline.py
│   ├── features.py
│   ├── prepare_dataset.py
│   ├── extract_dataset.py
│   ├── extract_sequences.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluate_test.py
│   └── error_analysis.py
├── ml_models/
│   ├── cnn_model.py
│   ├── rnn_model.py
│   ├── lstm_model.py
│   ├── gru_model.py
│   ├── transformer_model.py
│   ├── train_models.py
│   ├── train_transformer.py
│   ├── evaluate_models.py
│   └── compare_models.py
├── results/
│   ├── models/
│   ├── test_evaluation/
│   └── error_analysis/
├── main.py
├── streamapp.py
├── utils.py
├── lip.ipynb
└── requirements.txt
`",
",


- Python
- OpenCV
- MediaPipe
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- Streamlit
- Matplotlib

## 7. Current Limitations and Future Work

- Improve classification performance and generalization across unseen subjects.
- Investigate temporal modeling of exercise movements.
- Expand real-time exercise coverage beyond biceps curls and squats.
- Integrate the trained ML classifier into the real-time application.
- Improve feedback and evaluation across different camera viewpoints.

## Disclaimer

This project is an academic computer vision and machine learning project. Its exercise feedback is experimental and should not be treated as professional medical or fitness advice.
