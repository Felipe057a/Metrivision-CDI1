# Metrivision-CDI1:25M

Metrivision-CDI1 is a 25M-parameter multimodal vision model by Felipe Gabriel da Silva dos Santos, built for object detection, short image description, structured JSON output and text-guided object grounding.

Status: training in progress. Final weights, metrics and release files will be added after training and evaluation finish.

## What it does

- Detects objects and returns bounding boxes in image pixels.
- Describes an image with a short caption.
- Returns structured JSON with objects, counts and boxes.
- Receives a text request and grounds the requested object in the image.
- Uses image-text cross-attention between a CNN/FPN vision backbone, a text Transformer encoder and a caption decoder.

## Model

- Parameters: 25,972,694 trainable parameters in the full configuration.
- Input image size: 384 x 384 letterbox.
- Detector: FCOS-style heads over 80 COCO classes.
- Text: custom word-level tokenizer trained from the dataset text.
- Training data: curated COCO 2017 train subset with at least 62,000 unique images, object boxes, captions, diversified text queries and structured JSON targets.
- Training budget: up to 8.5 accumulated hours in the training script, with portable checkpoints for resuming across sessions.

## Repository files

- `train_colab.py` trains, evaluates, checkpoints and exports the model.
- `inference_loader.py` loads the exported weights for image and text inference.
- `detector_multimodal_25m_colab.ipynb` is the Colab notebook.
- `ad.html` is the launch announcement animation.
- `MODEL_CARD.md` documents intended use, limitations and evaluation status.
- `Modelfile` is the planned Ollama packaging file for the final GGUF weights.

## Planned Ollama use

The target command after the final weights are packaged and published is:

```bash
ollama run Metrivision-CDI1:25M
```

Ollama registry publishing normally uses a user namespace, so the published name may need to be `username/Metrivision-CDI1:25M` unless the model is accepted into the official library namespace. The current GGUF export uses a custom Metrivision architecture, so Ollama compatibility must be verified with the final weights before this command is advertised as working.

## Limitations

Metrivision-CDI1 is a basic multimodal vision model, not a general chatbot and not a safety-critical detector. Captions can be short or wrong. Text grounding works best for simple category, position and size requests. Do not use it for medical, driving, security or other high-risk decisions without independent validation.

## Data and licenses

Training uses COCO 2017 annotations and images. Review the COCO dataset terms and the licenses of the original images before commercial redistribution. A project license will be added with the final release.
