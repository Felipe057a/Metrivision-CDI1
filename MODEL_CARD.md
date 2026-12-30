# Model Card: Metrivision-CDI1:25M

## Model details

- Name: Metrivision-CDI1:25M
- Author: Felipe Gabriel da Silva dos Santos
- Type: multimodal vision model with object detection, image captioning, structured JSON output and text-guided grounding
- Parameters: 25,972,694 trainable parameters in the full configuration
- Architecture: residual CNN backbone, FPN, FCOS-style detection heads, text Transformer encoder, image-text cross-attention and caption decoder
- Input: RGB image, optional text query
- Output: detections with pixel boxes, short description, structured JSON and grounded boxes for a text request

## Training data

Curated COCO 2017 train subset with at least 62,000 unique images. Each example can include object boxes, a caption, diversified text queries generated from real annotations and a structured JSON target. Train, validation and test splits are separated by image.

## Intended use

Research, learning, prototyping, local vision experiments, camera overlays, dataset filtering and structured image understanding.

## Out of scope

Medical decisions, autonomous driving, surveillance identification, safety-critical monitoring and any use where a missed or wrong detection can cause harm.

## Evaluation status

Final evaluation is pending until training finishes. The release will report detection mAP50, precision, recall, text grounding accuracy, JSON validity and qualitative caption examples.

## Known limitations

- Basic caption quality with possible repetition or wrong objects.
- Grounding is strongest for simple category, position and size requests.
- Small, occluded and rare objects can be missed.
- COCO captions are short and mostly English.
- Custom GGUF architecture requires the project loader unless Ollama compatibility is proven with final weights.
