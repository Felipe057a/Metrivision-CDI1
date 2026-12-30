# Metrivision-CDI1:25M

Metrivision-CDI1 is a 25M-parameter multimodal vision model by Felipe Gabriel da Silva dos Santos. It detects objects, describes images, returns structured JSON and finds objects from a text request.

## Architecture

The complete model combines a residual CNN backbone, a feature pyramid network, FCOS-style detection heads, a Transformer text encoder, image-text cross-attention, a grounding head and a caption decoder with attention.

The full configuration has 25,972,694 trainable parameters and reads images at 384 x 384 resolution.

## Capabilities

- Object detection across 80 COCO classes
- Bounding boxes in image pixels
- Image description
- Structured JSON with objects, counts and coordinates
- Text-guided object grounding
- GGUF and ONNX exports
- Python inference loader
- Camera-ready detector output

## Training data

Metrivision-CDI1 is trained on a curated COCO 2017 subset with at least 62,000 unique images, object boxes, captions, diversified text queries and structured JSON targets.

## Editions

The complete edition contains the full detector and multimodal system. The Ollama edition brings Metrivision-CDI1 to the terminal for direct local use.

## Status

Training is in progress. Final weights and evaluation results will be published with the release.
