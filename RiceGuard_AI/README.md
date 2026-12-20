# RiceGuard AI – Rice Leaf Disease Detection System

Modular **Streamlit + TensorFlow/Keras** web application for classifying rice leaf images into four diagnostic categories:

- **Healthy Rice Leaf**
- **Bacterial Leaf Blight**
- **Brown Spot**
- **Rice Blast**

> **Educational Disclaimer:** RiceGuard AI is an educational and decision-support aid only, and is not a substitute for professional field diagnosis by a certified agronomist or local agricultural extension officer.

---

## Project Structure

```text
RiceGuard_AI/
├── main.py                         # Streamlit entry point
├── requirements.txt                # Python dependencies
├── README.md
├── app/                            # Streamlit UI pages
├── config/
│   └── settings.py                 # Central application configuration
├── model/
│   ├── predict.py                  # Real Keras model inference
│   ├── model_builder.py            # Custom CNN and MobileNetV2 architectures
│   └── saved_models/               # Downloaded model files (git-ignored)
│       ├── riceguard_model.keras
│       └── class_indices.json
├── preprocessing/
│   └── image_preprocessing.py      # Shared image preprocessing pipeline
├── utils/
│   ├── disease_information.py      # Disease information and disclaimer
│   └── history_manager.py          # Prediction history CSV management
├── data/                           # Generated application data (git-ignored)
│   ├── detection_history.csv       # Saved prediction records
│   └── detection_images/           # Permanently saved analysed images
└── tests/                          # Automated PyTest suite
```