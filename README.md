# Image Processing System

An offline-capable image processing application featuring face recognition, image similarity search, and AI-powered image captioning. Built to run on low-end devices without requiring a GPU or internet connection.

## Table of Contents

- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [Place Your Images](#1-place-your-images)
  - [Precompute Image Vectors](#2-precompute-image-vectors)
  - [Run the Application](#3-run-the-application)
- [How It Works](#how-it-works)
  - [Face Recognition](#face-recognition)
  - [Image Similarity Search](#image-similarity-search)
  - [Image Captioning](#image-captioning)
- [API Endpoints](#api-endpoints)
- [Configuration](#configuration)
- [Requirements](#requirements)

## Features

- **Face Recognition** - Register and authenticate users via webcam face scan
- **Image Similarity Search** - Find visually similar images from a dataset using deep feature extraction
- **Image Captioning** - Generate natural language descriptions of images using AI

## Tech Stack

| Component | Technology | Why It Was Chosen |
|---|---|---|
| Backend | Flask | Lightweight, minimal boilerplate, no heavy dependencies |
| Face Recognition | OpenCV (Haar Cascades + LBP) | Extremely lightweight, runs instantly on CPU, no GPU required |
| Image Similarity | MobileNetV2 (PyTorch) | Designed for mobile/edge devices, small model size, fast inference |
| Image Captioning | BLIP (HuggingFace transformers) | Smallest BLIP variant, efficient CPU-based text generation |
| Data Storage | Excel (openpyxl) + Pickle | No database server needed, fully offline, easy to inspect |
| Frontend | HTML, CSS, JavaScript | Zero build step, runs in any browser |

### Design Philosophy

Every component was selected for **offline and low-end device** compatibility:

- **No GPU required** - All models run on CPU
- **No internet required** - Models are loaded from local files (`local_files_only=True`)
- **No database server** - Data stored in Excel files and pickle
- **Minimal memory footprint** - MobileNetV2 is one of the smallest CNNs available; BLIP base is the lightest variant of its family

## Project Structure

```
image processing/
├── main.py                  # Flask app, routes, and API endpoints
├── config.py                # Directory paths and thresholds
├── extract_vectors.py       # Batch script to precompute image vectors
├── requirements.txt         # Python dependencies
├── data/
│   ├── users.xlsx           # User data and image vectors
│   └── face_encodings.pkl   # Stored face encodings
├── services/
│   ├── face_service.py      # Face detection, LBP encoding, matching
│   ├── image_search_service.py  # MobileNet features, BLIP captioning
│   └── excel_service.py     # Excel read/write operations
├── templates/               # HTML pages (Flask/Jinja2)
│   ├── base.html
│   ├── dashboard.html
│   ├── login.html
│   ├── register.html
│   ├── scan.html
│   └── search.html
├── static/
│   ├── css/style.css        # UI styling, dark mode support
│   ├── js/camera.js         # Webcam management, auto face detection
│   └── datasets/            # Image dataset for similarity search
└── uploads/
    └── faces/               # Captured face photos
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Place Your Images

For **image similarity search**, put your images in:

```
static/datasets/
```

Any filename works (e.g., `photo.jpg`, `IMG_20240501.png`, `000000002006.jpg`). No specific naming convention is required. The only requirements are:

- **Supported formats:** `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`, `.webp`
- **Unique filenames** — the system uses filenames to track which images have been processed
- **Valid images** — corrupted or unreadable files will be skipped

For **face registration**, no manual file placement is needed — the webcam captures and saves photos to `uploads/faces/` automatically.

### 2. Precompute Image Vectors

Before using image search, extract feature vectors from your dataset:

```bash
python extract_vectors.py
```

This processes all images in `static/datasets/` and stores their 1280-dimensional MobileNetV2 vectors in `data/users.xlsx`.

The script skips images that have already been processed. To re-extract vectors, delete the `image_vectors` sheet from `data/users.xlsx` and run the script again.

### 3. Run the Application

```bash
python main.py
```

The app starts at `http://127.0.0.1:5000`.

## How It Works

### Face Recognition

> Code: `services/face_service.py`

1. **Detection** - OpenCV Haar Cascade classifier locates the face in the frame (`face_service.py:29-36`)
2. **Preprocessing** - Face is cropped, converted to grayscale, resized to 100x100, and histogram-equalized (`face_service.py:22-26`)
3. **Feature Extraction** - Local Binary Pattern (LBP) texture descriptor computes a 256-dimensional histogram (`face_service.py:52-83`)
4. **Matching** - Cosine distance compares captured encoding against stored encodings, threshold: 0.55 (`face_service.py:128-153`)

### Image Similarity Search

> Code: `services/image_search_service.py`

1. **Feature Extraction** - MobileNetV2 (pretrained on ImageNet) strips its classification head, outputting a 1280-dimensional feature vector per image (`image_search_service.py:11-49`)
2. **Comparison** - Cosine similarity ranks all stored vectors against the query (`image_search_service.py:75-106`)
3. **Results** - Top 5 most similar images returned with similarity percentages

### Image Captioning

> Code: `services/image_search_service.py`

1. **Input** - Base64-encoded image passed to BLIP processor (`image_search_service.py:141-151`)
2. **Generation** - Three different text prompts generate diverse captions (`image_search_service.py:153-165`)
3. **Output** - Unique captions are combined into a single natural language description (`image_search_service.py:167-168`)

## API Endpoints

> Code: `main.py:14-233`

| Method | Endpoint | Description | Route |
|---|---|---|---|
| GET | `/` | Dashboard | `main.py:14-16` |
| GET | `/login` | Login page | `main.py:19-21` |
| GET | `/register` | Registration page | `main.py:24-26` |
| GET | `/search` | Image search page | `main.py:29-31` |
| GET | `/scan` | Face scan page | `main.py:34-36` |
| POST | `/api/capture` | Capture and encode a face photo | `main.py:39-70` |
| POST | `/api/register` | Register a new user with face encodings | `main.py:73-107` |
| POST | `/api/face_login` | Authenticate via face recognition | `main.py:110-143` |
| POST | `/api/email_login` | Authenticate via email/password | `main.py:146-172` |
| POST | `/api/image_search` | Find similar images | `main.py:194-215` |
| POST | `/api/analyze_image` | Generate image caption | `main.py:218-233` |
| GET | `/api/users` | List all registered users | `main.py:175-186` |

## Configuration

> Code: `config.py:1-12`

Edit `config.py`:

```python
THRESHOLD = 0.55  # Face matching distance threshold (lower = stricter) — config.py:9
```

## Requirements

- Python 3.10+
- No GPU required
- No internet required (after initial model download)

### Initial Model Downloads

On first run, two models are downloaded from the internet. After that, they are cached locally and never fetched again.

| Model | Source | Size | Used In | Purpose |
|---|---|---|---|---|
| MobileNetV2 | PyTorch Hub | ~14 MB | `image_search_service.py:15` | Image feature extraction for similarity search |
| BLIP (base) | HuggingFace Hub | ~990 MB | `image_search_service.py:35-36` | Image captioning text generation |

The OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) is bundled with the `opencv-python` package — no extra download needed (`face_service.py:17`).

Once downloaded, all models load from local cache. The code uses `local_files_only=True` for BLIP to ensure it never attempts internet access after the first run (`image_search_service.py:35`).
