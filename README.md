# Road Safety: Detection & Mitigation of Rain, Haze, and Fog using OpenCV

A computer vision pipeline that enhances image visibility under adverse weather conditions (rain, haze, fog), integrated into a Django web application for real-time object detection.

## Overview

Poor visibility caused by haze, fog, and rain significantly degrades the performance of vision-based systems such as autonomous driving and surveillance. This project implements an image enhancement pipeline that restores visibility in degraded images before passing them to an object detection stage, improving downstream detection reliability.

## Techniques Used

- **Dark Channel Prior (DCP)** — estimates and removes haze based on the observation that haze-free outdoor images typically contain very dark pixels in at least one color channel within local patches.
- **Guided Filtering** — refines the transmission map produced by DCP, smoothing noise while preserving sharp edges that a raw DCP estimate tends to blur or blocky-fy.
- **CNN-based Parameter Tuning** — adaptively tunes color and brightness restoration parameters per image using a convolutional neural network, rather than relying on fixed, manually chosen parameters that don't generalize well across varying weather/lighting conditions.

## Results

### Pipeline steps

Each step of the Dark Channel Prior method on a hazy road image:

![Pipeline steps](docs/images/pipeline.jpg)

### Before and after

**Fog**

![Fog: input vs dehazed](docs/images/fog.jpg)

**Haze**

![Haze: input vs dehazed](docs/images/haze.jpg)

**Rain with haze**

![Rain with haze: input vs dehazed](docs/images/rain_haze.jpg)

**Misty road**

![Misty road: input vs dehazed](docs/images/misty_road.jpg)

### Limitations

In very dense fog, where almost no detail is left in the image, the Dark Channel Prior can produce
blocky artefacts and bright patches around light sources such as headlights. It also reduces the
haze that comes with rain but does not remove the rain streaks themselves.

![Dense fog: input vs dehazed](docs/images/dense_fog.jpg)

## Architecture

- **Backend:** Django web application (`webapp/`)
- **Core Pipeline:** `webapp/rhfd/haze_removal.py` (image enhancement) and `object_detection/` (object detection)
- **Object Detection:** Real-time detection applied to enhanced output

## Evaluation

Enhancement quality was evaluated using standard, objective image quality metrics rather than visual inspection alone:

- **PSNR (Peak Signal-to-Noise Ratio)** — measures pixel-level fidelity relative to a reference
- **SSIM (Structural Similarity Index)** — measures perceptual/structural similarity relative to a reference

These metrics were used to compare enhancement techniques, identify failure modes, and determine the most reliable method for downstream object detection.

The figures below are the ones given in the project report and paper.

### Filter comparison

Accuracy and processing time of the transmission-map refinement filters:

| Filter                     | Accuracy (%) | Time (s) |
|----------------------------|-------------:|---------:|
| Gaussian filter            | 70           | 5        |
| Bilateral filter           | 88.3         | 3        |
| Laplacian matting filter   | 94           | 2        |
| **Guided filter (proposed)** | **99**     | **1**    |

### Dehazing quality (PSNR / SSIM)

Evaluated on the RESIDE dataset (4,000 training and 1,000 test hazy/clear image pairs):

| Method                           | PSNR (dB) | SSIM     |
|----------------------------------|----------:|---------:|
| Dark Channel Prior (DCP)         | 17.2      | 0.68     |
| Color Attenuation Prior (CAP)    | 18.5      | –        |
| DehazeNet (CNN)                  | –         | 0.81     |
| **Proposed hybrid method (HDLHR)** | **22.5** | **0.89** |

– : value shown only in the paper's comparison chart, not stated in the text.

### Classification accuracy

Confusion matrix for hazy vs. clear classification on 1,000 test images:

|                  | Predicted hazy | Predicted clear |
|------------------|---------------:|----------------:|
| **Actual hazy**  | 485            | 15              |
| **Actual clear** | 12             | 488             |

Metrics calculated from this confusion matrix:

| Metric                 | Hazy class | Clear class | Overall   |
|------------------------|-----------:|------------:|----------:|
| Precision              | 97.6%      | 97.0%       | 97.3%     |
| Recall (success rate)  | 97.0%      | 97.6%       | 97.3%     |
| F1 score               | 97.3%      | 97.3%       | 97.3%     |
| Accuracy               |            |             | **97.3%** |
| Error rate             |            |             | 2.7%      |

Overall precision, recall and F1 are macro averages of the two classes. Accuracy = (485 + 488) / 1000.

## Tech Stack

- Python
- OpenCV
- Django
- CNN (deep learning-based parameter tuning)

## Setup

Requires Python 3.6 (Anaconda recommended).

```bash
# Clone the repository
git clone <repo-url>
cd <repo-folder>/webapp

# Create an environment and install dependencies
conda create -n major python==3.6.9
conda activate major
pip install -r requirements.txt

# First time only: create the local database
python manage.py migrate

# Run the Django development server
python manage.py runserver
```

Open http://127.0.0.1:8000, upload an image and click **Predict**.

To run object detection on video (TensorFlow 1.14):

```bash
cd object_detection
pip install -r requirements.txt
python object_detection_ruf.py
```

## Project Structure

```
.
├── webapp/                     # Django web app
│   ├── manage.py
│   ├── requirements.txt
│   ├── RainHazeFogDetection/   # Django settings and URLs
│   ├── rhfd/                   # App: haze_removal.py (DCP pipeline), gf.py (guided filter), views.py
│   ├── templates/              # Upload and result pages
│   └── static/                 # CSS and images
├── docs/images/                # Result images used in this README
└── object_detection/           # TensorFlow Object Detection API (TF 1.x)
    ├── object_detection_ruf.py # Object detection on road video
    ├── faster_rcnn/            # Pre-trained Faster R-CNN model
    ├── demo/                   # Sample hazy images
    └── requirements.txt        # Full environment for the TensorFlow scripts
```

## Motivation

This project was developed to explore how classical computer vision techniques (Dark Channel Prior, guided filtering) can be combined with deep learning (CNN-based tuning) to improve image quality in real-world adverse weather conditions, with applications in surveillance and autonomous navigation.
