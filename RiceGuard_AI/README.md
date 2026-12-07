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
├── requirements.txt                # Pinned Python dependencies
├── app/                            # Streamlit UI pages (Home, Detect, Disease Library, History)
├── config/settings.py              # Single source of truth for classes, paths, image size & thresholds
├── model/
│   ├── predict.py                  # Inference wrapper (real Keras model + deterministic mock mode)
│   └── saved_models/               # Local model artifacts (git-ignored: riceguard_model.keras, class_indices.json)
├── preprocessing/
│   └── image_preprocessing.py      # Shared resize & normalization pipeline (train + inference parity)
├── utils/
│   ├── disease_information.py      # Agronomy knowledge base & safety disclaimer
│   └── history_manager.py          # Prediction history CSV persistence
└── tests/                          # Automated PyTest suite