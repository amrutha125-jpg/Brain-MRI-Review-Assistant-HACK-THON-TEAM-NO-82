# Brain MRI Review Assistant

Intelligent Brain MRI Analysis | Smart Imaging. Assisted Review.

An educational Streamlit dashboard for reviewing brain MRI dataset-classification
results with traditional machine learning. It is **not a medical diagnostic tool**.

## Project structure

```text
Brain MRI Review Assistant/
├── app.py
├── backend.py
├── train_model.py
├── requirements.txt
├── requirements-pdf.txt
├── README.md
├── dataset/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── models/
    └── mri_model.joblib
```

## 1. Copy your dataset

Copy the actual image files into their matching class folders:

- `dataset/glioma/`
- `dataset/meningioma/`
- `dataset/notumor/`
- `dataset/pituitary/`

Do not rename images just to fit the example. The folder names become the
class labels. Supported formats: JPG, JPEG, PNG and BMP.

## 2. Set up Python (Windows PowerShell)

```powershell
cd "path\to\MRI_Assistant"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use the venv interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 3. Train models

```powershell
python train_model.py
```

The script extracts HOG features, trains the configured image classifiers,
evaluates them on a held-out split, and saves `models/mri_model.joblib`.
The selected classifier is determined from the measured macro-F1 scores.

Exact byte-identical image files are grouped to prevent them crossing the
train/test split. The dataset does not contain patient identifiers, therefore
patient-independent validation cannot be guaranteed. This is an image-level
evaluation and is not clinical validation.

## 4. Start the web application

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal (usually http://localhost:8501).

## Features

- Overview dashboard with actual local review history
- Light and dark appearance toggle
- Upload and preview MRI scans (JPG, JPEG, PNG)
- Final predicted dataset class
- Searchable scan history stored locally in SQLite, with CSV export
- Optional PDF report download

The history interface displays up to 200 recent records, matching the existing
backend history API. Review status is not stored by the backend and is therefore
shown as untracked rather than estimated.

PDF report downloads are optional. The application still runs without ReportLab
and displays an installation message where the PDF button would appear. To
enable PDF reports, install the optional dependency:

```powershell
python -m pip install -r requirements-pdf.txt
```

## Important

> This application is an educational AI prototype and does not provide a medical
> diagnosis. All AI-generated predictions require qualified radiologist review.
> Final clinical decisions must be made by healthcare professionals.

The dataset does not provide patient identifiers, so patient-independent
validation cannot be guaranteed. Model performance is not clinical validation.
