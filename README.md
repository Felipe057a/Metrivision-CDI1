# Metrivision-CDI1:25M

Metrivision-CDI1 is a compact multimodal vision model created by Felipe Gabriel da Silva dos Santos. It was built to look at an image, understand what is there, locate objects and return the result in a form people and software can both use.

The complete model combines object detection, image description, structured JSON and text-guided grounding in a single 25M-parameter system. Give it an image and it can describe the scene, list the objects it found and place a box around each one. Give it a text request and it can search the image for the object you asked for.

An Ollama edition is also in preparation for people who want to run Metrivision-CDI1 directly from the terminal.

## Highlights

- 25,972,694 trainable parameters in the full configuration
- Object detection with bounding boxes in image pixels
- Short image descriptions generated from visual features
- Structured JSON with objects, counts and coordinates
- Text-guided grounding for finding a requested object
- Image-text cross-attention throughout the multimodal stack
- Portable checkpoints for resuming training across sessions
- GGUF weights, detector ONNX export and a Python inference loader
- Training data curated from COCO 2017 with at least 62,000 unique images

## How it works

Metrivision-CDI1 starts with a residual CNN vision backbone and a feature pyramid network. FCOS-style detection heads read those visual features and predict object classes, confidence scores and boxes across multiple scales.

A Transformer text encoder reads the user request. Cross-attention connects the words in that request to regions of the image, allowing the grounding head to return the boxes that match what was asked for.

A caption decoder with attention generates the image description and structured text output. The final JSON can also be assembled directly from the detections, keeping labels, counts and coordinates in a clean machine-readable format.

## Training

The model is trained on a curated COCO 2017 subset with unique images, object annotations, captions, diversified text queries and structured JSON targets. Training, validation and test images are separated to keep evaluation honest.

Training runs on Google Colab with mixed precision, periodic checkpoints and an accumulated time budget. Checkpoints contain the model, optimizer, scheduler, tokenizer, configuration and training state, so work can resume in a new session without starting again.

## Repository

- `train_colab.py` builds the dataset, trains the model, evaluates it and exports the release files.
- `inference_loader.py` loads the trained model for image and text inference.
- `detector_multimodal_25m_colab.ipynb` contains the Colab training notebook.
- `MODEL_CARD.md` presents the model, its architecture and its intended uses.
- `Modelfile` prepares the Ollama edition.
- `ad.html` contains the launch announcement animation.

## Status

Training is in progress. Final weights, evaluation results and release downloads will be published here when training finishes.

## Author

Created by Felipe Gabriel da Silva dos Santos.
