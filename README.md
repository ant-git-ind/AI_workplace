# AI Workplace Safety Monitor

A computer vision prototype that uses YOLO11 and OpenCV to detect people, safety equipment and potential PPE issues in construction images and videos. A Streamlit dashboard lets you review detections on a CPU.

## Features

- Detect people, hardhats, masks, safety vests, cones, machinery and vehicles.
- Flag visual detections of missing hardhats, masks and safety vests for review.
- Run inference on photos and videos through the dashboard.
- Explore dataset preparation, training and evaluation in Jupyter.
- Review precision, recall, mAP and per-class evaluation results.

## Project files

| File | Purpose |
| --- | --- |
| best.pt | Trained YOLO checkpoint used for inference |
| WorkplaceSafety_CPU_CodeOnly.ipynb | Jupyter notebook for the project workflow |
| WorkplaceSafety_Dashboard.py | Streamlit dashboard for photo and video detection |

## Setup

Use Python 3.11. Open a terminal in the repository folder.

~~~bash
git clone https://github.com/ant-git-ind/AI_workplace.git
cd AI_workplace
~~~

Install the dependencies. For a fresh CPU environment, install PyTorch from its CPU package index first.

~~~bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install ultralytics==8.4.253 streamlit opencv-python numpy pandas matplotlib pyyaml pillow jupyter
~~~

## Run the dashboard

Keep best.pt beside WorkplaceSafety_Dashboard.py. If the dashboard still points to a path on another computer, set its model path to the file in the repository.

~~~python
WEIGHTS = Path(__file__).resolve().parent / "best.pt"
~~~

Start the dashboard from the repository folder.

~~~bash
python -m streamlit run WorkplaceSafety_Dashboard.py
~~~

Open the local URL printed in the terminal. Upload a JPG, PNG or supported video file and select **Run detection**. The dashboard displays boxes for photos and can export an annotated video.

## Run the notebook

~~~bash
python -m jupyter notebook WorkplaceSafety_CPU_CodeOnly.ipynb
~~~

In the notebook settings, set MODEL_PATH to the location of best.pt if needed. Set IMAGE_PATH or VIDEO_PATH to a local media file. Keep RUN_TRAINING set to False for a quick demo. Enable the optional dataset, validation, test or video stages when needed.

Training and evaluation require the prepared dataset. The notebook can reuse a local data.yaml or prepare data from the linked Kaggle source. CPU training can take several hours.

## Model classes

Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest, machinery and vehicle.

## Limitations

This is an academic prototype. Predictions can miss objects or flag them incorrectly. A missing-PPE label is a visual review cue. The model does not verify which equipment a particular person is wearing or certify workplace safety. Review the results manually.

## Dataset credit

The project uses the Construction Site Safety dataset from Roboflow Universe, distributed through Kaggle.

- [Source project](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety)
- [Kaggle dataset](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow)
- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
