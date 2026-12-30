#!/usr/bin/env python3
"""Loader multimodal. Mantenha train_colab.py na mesma pasta."""
import argparse, json
from pathlib import Path
from train_colab import infer_image, load_model_weights
def main():
    p=argparse.ArgumentParser(); p.add_argument("checkpoint"); p.add_argument("image"); p.add_argument("--query",default=""); p.add_argument("--threshold",type=float,default=0.25); p.add_argument("--device",default="cpu")
    args=p.parse_args(); model,tokenizer=load_model_weights(Path(args.checkpoint),args.device)
    print(json.dumps(infer_image(model,tokenizer,args.image,args.query or None,args.threshold),indent=2,ensure_ascii=False))
if __name__=="__main__": main()
