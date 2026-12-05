# AI Fitness Trainer

### Demo

| Good form | Bad form |
|---|---|
| ![Good form](assets/demo_good.png) | ![Bad form](assets/demo_bad.png) |

Real-time exercise form analysis using pose estimation (MediaPipe) and machine learning.
The app counts reps and tells you whether your form is **good** or **bad** for biceps curls and squats,
and the `ml/` pipeline trains classifiers on a multi-view fitness video dataset.

## Features
- Rep counting and form feedback for **biceps curl** and **squat** (angle-based rules)
- Streamlit web app (`streamapp.py`) for uploading and analyzing videos
- OpenCV desktop demo (`main.py`)
- ML pipeline: feature extraction, Random Forest baseline, subject-independent split, error analysis
- Experimental deep models (CNN, LSTM, GRU, RNN, Transformer) in `ml_models/`

## Project structure
```
exercises/     rule-based exercise logic (biceps.py, squat.py)
ml/            dataset extraction, training, evaluation, error analysis
ml_models/     deep learning models (CNN / LSTM / GRU / RNN / Transformer)
results/       metrics, plots, error analysis
data/          sample test images and processed features
main.py        OpenCV demo
streamapp.py   Streamlit app
utils.py       angle calculation helper
```

## Setup
```bash
git clone https://github.com/ycusif/ai-fitness-trainer.git
cd ai-fitness-trainer
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Run
```bash
streamlit run streamapp.py     # web app
python main.py                 # OpenCV demo (set MODE inside the file)
```
Add your own videos to `data/test_videos/` (not included in the repo due to size).

## Dataset
Trained on *A Multi-View Raw Video Dataset of Seven Fitness Exercises* (26 subjects, 3 camera views,
good/bad form). The raw videos are **not** included. Place them in the folder described in the dataset README.

## Results
Random Forest, subject-independent held-out test set (60 videos, 5 subjects):

| Metric | Score |
|---|---|
| Accuracy | 58.3% |
| Macro F1 | 58.2% |

This is a modest baseline; sequence models and better features are the next step.

## Roadmap
- [x] Finish `ml_models/compare_models.py`
- [ ] Add more exercises to the live app
- [ ] Improve good/bad form accuracy

## License
MIT License. See the [LICENSE](LICENSE) file.

