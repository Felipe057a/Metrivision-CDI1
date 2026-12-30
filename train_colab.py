#!/usr/bin/env python3
"""Detector multimodal basico de ~25M parametros para Google Colab.

Imagem -> deteccoes FCOS, descricao curta, JSON estruturado e grounding
por pedido em texto, com atencao Transformer e cross-attention imagem-texto.
Treino retomavel entre sessoes/contas com orcamento acumulado de tempo.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, math, os, random, re, shutil, subprocess, sys, time, urllib.request, zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

CLASSES = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]
CLASSES_PT = ["pessoa","bicicleta","carro","moto","aviao","onibus","trem","caminhao","barco","semaforo","hidrante","placa de pare","parquimetro","banco","passaro","gato","cachorro","cavalo","ovelha","vaca","elefante","urso","zebra","girafa","mochila","guarda chuva","bolsa","gravata","mala","frisbee","esquis","snowboard","bola","pipa","taco de beisebol","luva de beisebol","skate","prancha de surfe","raquete de tenis","garrafa","taca","copo","garfo","faca","colher","tigela","banana","maca","sanduiche","laranja","brocolis","cenoura","cachorro quente","pizza","rosquinha","bolo","cadeira","sofa","planta em vaso","cama","mesa","vaso sanitario","tv","notebook","mouse","controle remoto","teclado","celular","micro ondas","forno","torradeira","pia","geladeira","livro","relogio","vaso","tesoura","ursinho","secador de cabelo","escova de dentes"]
COCO_IMAGES_URL = "http://images.cocodataset.org/zips/train2017.zip"
COCO_ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
SPECIALS = ["<pad>","<bos>","<eos>","<unk>","<caption>","<json>","<query>"]
TOKEN_RE = re.compile(r"[a-z0-9]+|[{}[\]:,.\"]")

@dataclass
class ModelConfig:
    architecture: str = "detector_multimodal_25m_fcos_attention"
    num_classes: int = 80
    widths: tuple[int,...] = (64,128,256,448)
    blocks: tuple[int,...] = (2,3,4,3)
    fpn_channels: int = 160
    head_channels: int = 192
    head_layers: int = 3
    strides: tuple[int,...] = (8,16,32)
    input_size: int = 384
    vocab_size: int = 6000
    text_dim: int = 256
    text_layers: int = 3
    decoder_layers: int = 3
    text_heads: int = 8
    max_text_len: int = 48
    max_caption_len: int = 64

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
def assert_parameter_budget(model: nn.Module) -> int:
    total = count_parameters(model)
    if not 24_000_000 <= total <= 26_000_000:
        raise RuntimeError(f"Parametros fora da faixa 24M-26M: {total:,}")
    return total

class Tokenizer:
    def __init__(self, vocab: list[str] | None = None):
        self.vocab = list(vocab or SPECIALS)
        self.stoi = {t:i for i,t in enumerate(self.vocab)}
    @staticmethod
    def tokenize(text: str) -> list[str]:
        return TOKEN_RE.findall(text.lower())
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 6000) -> "Tokenizer":
        counter: collections.Counter[str] = collections.Counter()
        for text in texts:
            counter.update(cls.tokenize(text))
        vocab = list(SPECIALS)
        for token,_ in counter.most_common():
            if token not in vocab:
                vocab.append(token)
            if len(vocab) >= vocab_size:
                break
        while len(vocab) < vocab_size:
            vocab.append(f"<extra_{len(vocab)}>")
        return cls(vocab[:vocab_size])
    def encode(self, text: str, max_len: int, task: str | None = None) -> list[int]:
        ids = [self.stoi["<bos>"]]
        if task:
            ids.append(self.stoi.get(task, self.stoi["<unk>"]))
        ids += [self.stoi.get(t, self.stoi["<unk>"]) for t in self.tokenize(text)]
        ids.append(self.stoi["<eos>"])
        return ids[:max_len]
    def decode(self, ids: Iterable[int]) -> str:
        toks=[]
        for i in ids:
            t=self.vocab[int(i)] if 0 <= int(i) < len(self.vocab) else "<unk>"
            if t=="<eos>": break
            if t not in SPECIALS and not t.startswith("<extra_"):
                toks.append(t)
        text=" ".join(toks)
        return re.sub(r' ([{}[\]:,.])', r'\1', text).replace('" ','"').replace(' "','"')
    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"vocab":self.vocab},ensure_ascii=False),encoding="utf-8")
    @classmethod
    def load(cls, path: Path) -> "Tokenizer":
        return cls(json.loads(path.read_text(encoding="utf-8"))["vocab"])

class ConvNormAct(nn.Module):
    def __init__(self, cin:int, cout:int, k:int=3, stride:int=1, norm:str="bn", act:bool=True):
        super().__init__(); self.conv=nn.Conv2d(cin,cout,k,stride=stride,padding=k//2,bias=False)
        self.norm=nn.BatchNorm2d(cout) if norm=="bn" else nn.GroupNorm(8,cout) if norm=="gn" else nn.Identity()
        self.act=nn.ReLU(inplace=True) if act else nn.Identity()
    def forward(self,x): return self.act(self.norm(self.conv(x)))
class BasicBlock(nn.Module):
    def __init__(self,cin:int,cout:int,stride:int=1):
        super().__init__(); self.conv1=ConvNormAct(cin,cout,3,stride); self.conv2=ConvNormAct(cout,cout,3,act=False)
        self.shortcut=ConvNormAct(cin,cout,1,stride,act=False) if cin!=cout or stride!=1 else nn.Identity(); self.relu=nn.ReLU(inplace=True)
    def forward(self,x): return self.relu(self.conv2(self.conv1(x))+self.shortcut(x))
class Backbone(nn.Module):
    def __init__(self,widths,blocks):
        super().__init__(); self.stem=ConvNormAct(3,widths[0],3,2); stages=[]; cin=widths[0]
        for width,count in zip(widths,blocks):
            layers=[BasicBlock(cin,width,2)]+[BasicBlock(width,width) for _ in range(count-1)]; stages.append(nn.Sequential(*layers)); cin=width
        self.stages=nn.ModuleList(stages)
    def forward(self,x):
        x=self.stem(x); outs=[]
        for stage in self.stages: x=stage(x); outs.append(x)
        return outs[1:]
class FPN(nn.Module):
    def __init__(self,channels,out):
        super().__init__(); self.laterals=nn.ModuleList(ConvNormAct(c,out,1,norm="gn") for c in channels); self.smooth=nn.ModuleList(ConvNormAct(out,out,3,norm="gn") for _ in channels)
    def forward(self,features):
        lat=[layer(x) for layer,x in zip(self.laterals,features)]
        for i in range(len(lat)-2,-1,-1): lat[i]=lat[i]+F.interpolate(lat[i+1],size=lat[i].shape[-2:],mode="nearest")
        return [layer(x) for layer,x in zip(self.smooth,lat)]
class HeadTower(nn.Module):
    def __init__(self,cin,channels,layers):
        super().__init__(); mods=[]; cur=cin
        for _ in range(layers): mods.append(ConvNormAct(cur,channels,3,norm="gn")); cur=channels
        self.layers=nn.Sequential(*mods)
    def forward(self,x): return self.layers(x)

class MultimodalDetector(nn.Module):
    def __init__(self, config: ModelConfig | None = None):
        super().__init__(); self.config=config or ModelConfig(); c=self.config
        self.backbone=Backbone(c.widths,c.blocks); self.fpn=FPN(c.widths[1:],c.fpn_channels)
        self.cls_tower=HeadTower(c.fpn_channels,c.head_channels,c.head_layers); self.reg_tower=HeadTower(c.fpn_channels,c.head_channels,c.head_layers)
        self.cls_pred=nn.Conv2d(c.head_channels,c.num_classes,3,padding=1); self.reg_pred=nn.Conv2d(c.head_channels,4,3,padding=1); self.ctr_pred=nn.Conv2d(c.head_channels,1,3,padding=1)
        self.image_proj=nn.Conv2d(c.fpn_channels,c.text_dim,1)
        self.ground_proj=nn.Conv2d(c.fpn_channels,c.text_dim,1)
        self.ground_head=nn.Sequential(nn.Linear(c.text_dim,c.text_dim),nn.ReLU(inplace=True),nn.Linear(c.text_dim,1))
        self.embedding=nn.Embedding(c.vocab_size,c.text_dim,padding_idx=0)
        self.pos_embedding=nn.Embedding(max(c.max_text_len,c.max_caption_len)+8,c.text_dim)
        enc_layer=nn.TransformerEncoderLayer(c.text_dim,c.text_heads,dim_feedforward=c.text_dim*4,dropout=0.1,batch_first=True,activation="gelu",norm_first=True)
        self.text_encoder=nn.TransformerEncoder(enc_layer,c.text_layers)
        dec_layer=nn.TransformerDecoderLayer(c.text_dim,c.text_heads,dim_feedforward=c.text_dim*4,dropout=0.1,batch_first=True,activation="gelu",norm_first=True)
        self.text_decoder=nn.TransformerDecoder(dec_layer,c.decoder_layers)
        self.cross_attention=nn.MultiheadAttention(c.text_dim,c.text_heads,dropout=0.1,batch_first=True)
        self.decoder_norm=nn.LayerNorm(c.text_dim)
        self._init_weights()
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m,nn.Conv2d):
                nn.init.kaiming_normal_(m.weight,mode="fan_out",nonlinearity="relu")
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m,(nn.BatchNorm2d,nn.GroupNorm,nn.LayerNorm)):
                if m.weight is not None: nn.init.ones_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)
        for pred in (self.cls_pred,self.reg_pred,self.ctr_pred):
            nn.init.normal_(pred.weight,std=0.01); nn.init.zeros_(pred.bias)
        nn.init.constant_(self.cls_pred.bias,-math.log(99.0))
        nn.init.normal_(self.embedding.weight,std=0.02); nn.init.normal_(self.pos_embedding.weight,std=0.02)
        with torch.no_grad(): self.embedding.weight[0].zero_()
        nn.init.normal_(self.ground_head[-1].weight,std=0.01); nn.init.constant_(self.ground_head[-1].bias,-4.6)
    def config_dict(self): return asdict(self.config)
    def encode_image(self,x):
        features=self.fpn(self.backbone(x)); outputs=[]
        for feat in features:
            cls=self.cls_pred(self.cls_tower(feat)); reg_feat=self.reg_tower(feat)
            outputs.append((cls,self.reg_pred(reg_feat),self.ctr_pred(reg_feat)))
        return features,outputs
    def encode_text(self,ids):
        pos=torch.arange(ids.shape[1],device=ids.device)[None,:]
        h=self.embedding(ids)+self.pos_embedding(pos)
        return self.text_encoder(h,src_key_padding_mask=(ids==0))
    def image_tokens(self,features):
        tokens=self.image_proj(features[-1]).flatten(2).transpose(1,2)
        pos=torch.arange(tokens.shape[1],device=tokens.device)[None,:]
        return tokens+self.pos_embedding(pos % self.pos_embedding.num_embeddings)
    def grounding_scores(self,features,text_hidden,text_ids):
        scores=[]
        for feat in features:
            q=self.ground_proj(feat).flatten(2).transpose(1,2)
            fused,_=self.cross_attention(q,text_hidden,text_hidden,key_padding_mask=(text_ids==0),need_weights=False)
            fused=fused+q
            scores.append(self.ground_head(fused).squeeze(-1))
        return scores
    def decode_text(self,features,target_ids):
        memory=self.image_tokens(features); pos=torch.arange(target_ids.shape[1],device=target_ids.device)[None,:]
        h=self.embedding(target_ids)+self.pos_embedding(pos)
        mask=torch.triu(torch.ones(target_ids.shape[1],target_ids.shape[1],device=target_ids.device,dtype=torch.bool),diagonal=1)
        out=self.text_decoder(h,memory,tgt_mask=mask,tgt_key_padding_mask=(target_ids==0))
        return F.linear(self.decoder_norm(out),self.embedding.weight)
    def forward(self,images,query_ids=None,caption_ids=None):
        features,det_outputs=self.encode_image(images); result={"features":features,"det_outputs":det_outputs}
        if query_ids is not None:
            text_hidden=self.encode_text(query_ids); result["text_hidden"]=text_hidden
            result["ground_scores"]=self.grounding_scores(features,text_hidden,query_ids)
        if caption_ids is not None:
            result["caption_logits"]=self.decode_text(features,caption_ids[:,:-1])
        return result
    @torch.no_grad()
    def generate_text(self,images,tokenizer:Tokenizer,task:str="<caption>",max_len:int=48):
        self.eval(); features,_=self.encode_image(images)
        ids=torch.tensor([[tokenizer.stoi["<bos>"],tokenizer.stoi[task]]],device=images.device)
        for _ in range(max_len):
            logits=self.decode_text(features,ids)[:,-1].clone()
            logits[:,0]=-1e9
            for prev in set(ids[0].tolist()):
                if prev not in (tokenizer.stoi["<bos>"],tokenizer.stoi[task]): logits[:,prev]-=2.0
            nxt=int(torch.argmax(logits,dim=-1).item()); ids=torch.cat([ids,torch.tensor([[nxt]],device=images.device)],dim=1)
            if nxt==tokenizer.stoi["<eos>"]: break
        return tokenizer.decode(ids[0].tolist())

def sha256_file(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()
def download_file(url:str,dest:Path)->Path:
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.stat().st_size>0: return dest
    tmp=dest.with_suffix(dest.suffix+".part")
    if shutil.which("curl"):
        subprocess.run(["curl","-L","--fail","--retry","5","-C","-","-o",str(tmp),url],check=True)
    else:
        urllib.request.urlretrieve(url,tmp)
    tmp.replace(dest); return dest
def unzip_once(zip_path:Path,dest:Path,marker:str)->None:
    if (dest/marker).exists(): return
    dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(zip_path) as z: z.extractall(dest)

def position_words(box,w,h):
    cx=(box["x_min"]+box["x_max"])/2/max(1,w); cy=(box["y_min"]+box["y_max"])/2/max(1,h)
    horiz="left" if cx<0.38 else "right" if cx>0.62 else "center"
    vert="top" if cy<0.38 else "bottom" if cy>0.62 else "middle"
    area=((box["x_max"]-box["x_min"])*(box["y_max"]-box["y_min"]))/max(1,w*h)
    size="large" if area>0.18 else "small" if area<0.025 else "medium sized"
    return horiz,vert,size
def make_queries(objects,w,h,rng:random.Random)->list[dict[str,Any]]:
    queries=[]
    counts=collections.Counter(o["class"] for o in objects)
    for idx,obj in enumerate(objects):
        horiz,vert,size=position_words(obj["bbox"],w,h); cls=obj["class"]; pt=CLASSES_PT[obj["class_id"]]
        templates=[f"find the {cls}",f"detect the {size} {cls}",f"where is the {cls} on the {horiz}",f"locate the {cls} near the {vert} {horiz}",f"encontre {pt}",f"detecte {pt}"]
        if counts[cls]>1: templates.append(f"find the {size} {cls} on the {horiz} side")
        text=rng.choice(templates)
        queries.append({"text":text,"target_index":idx,"class":cls,"class_id":obj["class_id"],"bbox":obj["bbox"]})
    rng.shuffle(queries); return queries[:8]
def structured_json(caption,objects,w,h):
    counts=collections.Counter(o["class"] for o in objects)
    return {"description":caption,"image_width":w,"image_height":h,"object_counts":dict(sorted(counts.items())),
            "objects":[{"class":o["class"],"class_id":o["class_id"],"bbox_pixels":o["bbox"],
                        "bbox_normalized":{k:round(v/(w if "x" in k else h),4) for k,v in o["bbox"].items()}} for o in objects]}

def prepare_dataset(data_dir:Path,total:int=62000,seed:int=20261229,smoke:bool=False)->list[dict[str,Any]]:
    data_dir.mkdir(parents=True,exist_ok=True); manifest_path=data_dir/"manifest.jsonl"
    if manifest_path.exists():
        records=[json.loads(x) for x in manifest_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        if len(records)>=total: return records[:total]
    if smoke:
        return create_synthetic_dataset(data_dir,total,seed)
    ann_zip=download_file(COCO_ANNOTATIONS_URL,data_dir/"annotations_trainval2017.zip")
    unzip_once(ann_zip,data_dir,"annotations/instances_train2017.json")
    instances=json.loads((data_dir/"annotations/instances_train2017.json").read_text())
    captions=json.loads((data_dir/"annotations/captions_train2017.json").read_text())
    cat_to_class={c["id"]:i for i,c in enumerate(sorted(instances["categories"],key=lambda x:x["id"]))}
    # COCO category ids are not contiguous; map by canonical class name order.
    name_to_class={name:i for i,name in enumerate(CLASSES)}
    cat_to_class={c["id"]:name_to_class[c["name"]] for c in instances["categories"] if c["name"] in name_to_class}
    caps=collections.defaultdict(list)
    for ann in captions["annotations"]:
        text=" ".join(str(ann["caption"]).strip().split())
        if 4<=len(text.split())<=28: caps[ann["image_id"]].append(text)
    objs=collections.defaultdict(list)
    for ann in instances["annotations"]:
        if ann.get("iscrowd") or ann["category_id"] not in cat_to_class: continue
        x,y,w,h=[float(v) for v in ann["bbox"]]
        if w<8 or h<8 or ann.get("area",w*h)<256: continue
        cid=cat_to_class[ann["category_id"]]
        objs[ann["image_id"]].append({"class":CLASSES[cid],"class_id":cid,"bbox":{"x_min":int(round(x)),"y_min":int(round(y)),"x_max":int(round(x+w)),"y_max":int(round(y+h))},"area":float(ann.get("area",w*h))})
    candidates=[]
    for img in instances["images"]:
        iid=img["id"]; objects=objs.get(iid,[])
        if img["width"]<320 or img["height"]<240 or not (1<=len(objects)<=30) or not caps.get(iid): continue
        # Quality score favors clear, diverse, not overcrowded images.
        diversity=len({o["class_id"] for o in objects}); score=diversity*2+min(len(objects),12)*0.25+min(img["width"]*img["height"]/500000,2)
        candidates.append((score,img,objects))
    rng=random.Random(seed); rng.shuffle(candidates)
    # Greedy class coverage first, then quality with randomness retained by shuffle tie behavior.
    candidates.sort(key=lambda x:x[0],reverse=True)
    selected=[]; seen_classes=collections.Counter(); pool=list(candidates)
    while pool and len(selected)<min(total,3000):
        best=max(pool[:4000],key=lambda x:sum(1/(1+seen_classes[o["class_id"]]) for o in x[2])+x[0]*0.05)
        pool.remove(best); selected.append(best)
        for o in best[2]: seen_classes[o["class_id"]]+=1
    selected.extend(pool[:max(0,total-len(selected))])
    if len(selected)<total: raise RuntimeError(f"Candidatos de qualidade insuficientes: {len(selected)} < {total}")
    images_zip=download_file(COCO_IMAGES_URL,data_dir/"train2017.zip")
    unzip_once(images_zip,data_dir,"train2017")
    records=[]; seen_ids=set(); seen_hashes=set(); extras=[c for c in candidates if c not in selected]
    queue=selected+extras
    for score,img,objects in queue:
        if len(records)>=total: break
        iid=img["id"]
        if iid in seen_ids: continue
        path=data_dir/"train2017"/img["file_name"]
        if not path.exists(): continue
        try:
            with Image.open(path) as im: im.verify()
        except Exception: continue
        digest=sha256_file(path)
        if digest in seen_hashes: continue
        w,h=img["width"],img["height"]; clean=[]
        for o in objects:
            b=o["bbox"]; b={"x_min":max(0,min(w-1,b["x_min"])),"y_min":max(0,min(h-1,b["y_min"])),"x_max":max(1,min(w,b["x_max"])),"y_max":max(1,min(h,b["y_max"]))}
            if b["x_max"]>b["x_min"] and b["y_max"]>b["y_min"]: clean.append({"class":o["class"],"class_id":o["class_id"],"bbox":b})
        if not clean: continue
        caption=sorted(caps[iid],key=lambda x:abs(len(x.split())-12))[0]
        rec_rng=random.Random(seed+iid)
        record={"image_id":iid,"file":f"train2017/{img['file_name']}","width":w,"height":h,"sha256":digest,"source":"COCO 2017 train official","caption":caption,"objects":clean,"queries":make_queries(clean,w,h,rec_rng),"structured_json":structured_json(caption,clean,w,h),"quality_score":round(float(score),4)}
        records.append(record); seen_ids.add(iid); seen_hashes.add(digest)
        if len(records)%5000==0: print(f"Dataset curado {len(records)}/{total}",flush=True)
    if len(records)<total: raise RuntimeError(f"Dataset fechou com {len(records)} de {total}")
    rng.shuffle(records)
    n_train=int(total*0.90); n_val=int(total*0.05)
    for i,rec in enumerate(records): rec["split"]="train" if i<n_train else "val" if i<n_train+n_val else "test"
    with manifest_path.open("w",encoding="utf-8") as f:
        for rec in records: f.write(json.dumps(rec,ensure_ascii=False)+"\n")
    return records

def create_synthetic_dataset(data_dir:Path,total:int,seed:int)->list[dict[str,Any]]:
    rng=random.Random(seed); img_dir=data_dir/"synthetic"; img_dir.mkdir(parents=True,exist_ok=True); records=[]
    colors=[(220,40,40),(40,180,80),(50,90,230),(230,180,40)]
    for i in range(total):
        w,h=320,240; im=Image.new("RGB",(w,h),(235,235,225)); draw=ImageDraw.Draw(im); objects=[]
        for j in range(1+i%3):
            cid=(i+j*7)%80; bw,bh=55+j*18,45+j*14; x=15+((i*37+j*83)%(w-bw-25)); y=15+((i*53+j*61)%(h-bh-25))
            draw.rectangle([x,y,x+bw,y+bh],fill=colors[(i+j)%len(colors)],outline=(0,0,0),width=3)
            objects.append({"class":CLASSES[cid],"class_id":cid,"bbox":{"x_min":x,"y_min":y,"x_max":x+bw,"y_max":y+bh}})
        path=img_dir/f"synthetic_{i:04d}.jpg"; im.save(path,quality=92)
        caption=f"a scene with {' and '.join(o['class'] for o in objects)}"
        rec={"image_id":900000+i,"file":f"synthetic/{path.name}","width":w,"height":h,"sha256":sha256_file(path),"source":"synthetic smoke","caption":caption,"objects":objects,"queries":make_queries(objects,w,h,random.Random(seed+i)),"structured_json":structured_json(caption,objects,w,h),"split":"train" if i<max(1,int(total*.75)) else "val" if i<max(2,int(total*.88)) else "test"}
        records.append(rec)
    with (data_dir/"manifest.jsonl").open("w",encoding="utf-8") as f:
        for rec in records: f.write(json.dumps(rec,ensure_ascii=False)+"\n")
    return records

def letterbox_params(w,h,size):
    scale=min(size/w,size/h); nw,nh=round(w*scale),round(h*scale); return scale,(size-nw)//2,(size-nh)//2,nw,nh
class MultimodalDataset(Dataset):
    def __init__(self,records,data_dir,tokenizer,image_size=384,train=True,seed=20261229):
        self.records=records; self.data_dir=Path(data_dir); self.tokenizer=tokenizer; self.image_size=image_size; self.train=train; self.seed=seed
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        rec=self.records[index]; rng=random.Random(self.seed+index*1009+random.randint(0,999999) if self.train else self.seed+index)
        image=Image.open(self.data_dir/rec["file"]).convert("RGB"); w,h=image.size; objects=json.loads(json.dumps(rec["objects"]))
        if self.train and rng.random()<0.5:
            image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            for o in objects:
                b=o["bbox"]; o["bbox"]={"x_min":w-b["x_max"],"y_min":b["y_min"],"x_max":w-b["x_min"],"y_max":b["y_max"]}
        if self.train and rng.random()<0.35:
            image=ImageEnhance.Brightness(image).enhance(rng.uniform(0.85,1.15)); image=ImageEnhance.Color(image).enhance(rng.uniform(0.85,1.15))
        scale,pad_x,pad_y,nw,nh=letterbox_params(w,h,self.image_size)
        canvas=Image.new("RGB",(self.image_size,self.image_size),(114,114,114)); canvas.paste(image.resize((nw,nh),Image.Resampling.BILINEAR),(pad_x,pad_y))
        arr=np.asarray(canvas,dtype=np.float32)/255.0; arr=(arr-np.array([.485,.456,.406],dtype=np.float32))/np.array([.229,.224,.225],dtype=np.float32)
        boxes=[]; labels=[]
        for o in objects:
            b=o["bbox"]; boxes.append([b["x_min"]*scale+pad_x,b["y_min"]*scale+pad_y,b["x_max"]*scale+pad_x,b["y_max"]*scale+pad_y]); labels.append(o["class_id"])
        queries=make_queries(objects,w,h,rng) if objects else [{"text":"find the object","bbox":{"x_min":0,"y_min":0,"x_max":w,"y_max":h}}]
        query=rng.choice(queries); qb=query["bbox"]
        query_box=[qb["x_min"]*scale+pad_x,qb["y_min"]*scale+pad_y,qb["x_max"]*scale+pad_x,qb["y_max"]*scale+pad_y]
        use_json=rng.random()<0.35
        if use_json:
            counts=collections.Counter(o["class"] for o in objects)
            target=json.dumps({"description":rec["caption"],"objects":[{"class":k,"count":v} for k,v in sorted(counts.items())]},ensure_ascii=False,separators=(",",":"))
            task="<json>"
        else:
            target=rec["caption"]; task="<caption>"
        return {"image":torch.from_numpy(arr.transpose(2,0,1).copy()),"boxes":torch.tensor(boxes,dtype=torch.float32),"labels":torch.tensor(labels,dtype=torch.long),
                "query_ids":torch.tensor(self.tokenizer.encode(query["text"],32,"<query>"),dtype=torch.long),"query_box":torch.tensor(query_box,dtype=torch.float32),
                "caption_ids":torch.tensor(self.tokenizer.encode(target,64,task),dtype=torch.long),"query_text":query["text"],"record":rec,"orig_size":(w,h),"letterbox":(scale,pad_x,pad_y)}
def collate(batch):
    def pad(seqs):
        maxlen=max(len(x) for x in seqs); out=torch.zeros(len(seqs),maxlen,dtype=torch.long)
        for i,x in enumerate(seqs): out[i,:len(x)]=x
        return out
    return {"images":torch.stack([b["image"] for b in batch]),"boxes":[b["boxes"] for b in batch],"labels":[b["labels"] for b in batch],
            "query_ids":pad([b["query_ids"] for b in batch]),"query_boxes":torch.stack([b["query_box"] for b in batch]),"caption_ids":pad([b["caption_ids"] for b in batch]),
            "query_texts":[b["query_text"] for b in batch],"records":[b["record"] for b in batch],"orig_sizes":[b["orig_size"] for b in batch],"letterboxes":[b["letterbox"] for b in batch]}

def point_grid(h,w,stride,device):
    ys=torch.arange(h,device=device)*stride+stride/2; xs=torch.arange(w,device=device)*stride+stride/2
    yy,xx=torch.meshgrid(ys,xs,indexing="ij"); return torch.stack([xx,yy],dim=-1).reshape(-1,2)
def fcos_targets(outputs,boxes_list,labels_list,strides):
    cls_targets=[]; reg_targets=[]; ctr_targets=[]; pos_masks=[]
    for level,(cls,reg,ctr) in enumerate(outputs):
        b,_,h,w=cls.shape; points=point_grid(h,w,strides[level],cls.device); stride=strides[level]
        cls_t=torch.full((b,h*w),-1,device=cls.device,dtype=torch.long); reg_t=torch.zeros(b,h*w,4,device=cls.device); ctr_t=torch.zeros(b,h*w,device=cls.device)
        for i in range(b):
            boxes=boxes_list[i].to(cls.device); labels=labels_list[i].to(cls.device)
            if len(boxes)==0: continue
            left=points[:,0:1]-boxes[None,:,0]; top=points[:,1:2]-boxes[None,:,1]; right=boxes[None,:,2]-points[:,0:1]; bottom=boxes[None,:,3]-points[:,1:2]
            dist=torch.stack([left,top,right,bottom],dim=-1); inside=(dist.min(dim=-1).values>0)
            # FCOS size ranges by level reduce huge/tiny assignment ambiguity.
            max_dist=dist.max(dim=-1).values
            if level==0: inside &= max_dist<=96
            elif level==1: inside &= (max_dist>64)&(max_dist<=224)
            else: inside &= max_dist>160
            areas=(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]); areas=areas[None,:].expand_as(max_dist).clone(); areas[~inside]=1e9
            chosen=torch.argmin(areas,dim=1); valid=inside.any(dim=1)
            if valid.any():
                idx=torch.arange(h*w,device=cls.device)[valid]; obj=chosen[valid]
                cls_t[i,idx]=labels[obj]; chosen_dist=dist[idx,obj]
                reg_t[i,idx]=torch.log((chosen_dist/stride).clamp(min=1e-4))
                ctr_t[i,idx]=torch.sqrt((chosen_dist[:,0].clamp(min=0)*chosen_dist[:,2].clamp(min=0))/(chosen_dist[:,1].clamp(min=0)*chosen_dist[:,3].clamp(min=0)+1e-6)).clamp(max=1)
                # Correct centerness formula below overwrites safely.
                ctr_t[i,idx]=torch.sqrt((torch.minimum(chosen_dist[:,0],chosen_dist[:,2])/torch.maximum(chosen_dist[:,0],chosen_dist[:,2]).clamp(min=1))*(torch.minimum(chosen_dist[:,1],chosen_dist[:,3])/torch.maximum(chosen_dist[:,1],chosen_dist[:,3]).clamp(min=1))).clamp(0,1)
        cls_targets.append(cls_t); reg_targets.append(reg_t); ctr_targets.append(ctr_t); pos_masks.append(cls_t>=0)
    return cls_targets,reg_targets,ctr_targets,pos_masks
def sigmoid_focal_loss(logits,targets,alpha=0.25,gamma=2.0):
    p=torch.sigmoid(logits); ce=F.binary_cross_entropy_with_logits(logits,targets,reduction="none")
    pt=p*targets+(1-p)*(1-targets); alpha_t=alpha*targets+(1-alpha)*(1-targets)
    return (alpha_t*(1-pt)**gamma*ce).sum()/max(1,int(targets.sum().item()))
def compute_losses(model,outputs,batch):
    device=batch["images"].device; det=outputs["det_outputs"]
    cls_t,reg_t,ctr_t,pos=fcos_targets(det,batch["boxes"],batch["labels"],model.config.strides)
    cls_loss=reg_loss=ctr_loss=ground_loss=torch.zeros((),device=device); positives=0
    for level,(cls,reg,ctr) in enumerate(det):
        b,_,h,w=cls.shape; cls_flat=cls.permute(0,2,3,1).reshape(b,h*w,-1); reg_flat=reg.permute(0,2,3,1).reshape(b,h*w,4); ctr_flat=ctr.reshape(b,h*w)
        target_onehot=torch.zeros_like(cls_flat); valid=pos[level]
        if valid.any(): target_onehot[valid,cls_t[level][valid]]=1
        cls_loss=cls_loss+sigmoid_focal_loss(cls_flat,target_onehot)
        if valid.any():
            reg_loss=reg_loss+F.smooth_l1_loss(reg_flat[valid],reg_t[level][valid],reduction="mean")
            ctr_loss=ctr_loss+F.binary_cross_entropy_with_logits(ctr_flat[valid],ctr_t[level][valid])
            positives+=int(valid.sum())
        # Grounding point supervision.
        points=point_grid(h,w,model.config.strides[level],device); qboxes=batch["query_boxes"].to(device)
        inside=(points[None,:,0]>qboxes[:,None,0])&(points[None,:,0]<qboxes[:,None,2])&(points[None,:,1]>qboxes[:,None,1])&(points[None,:,1]<qboxes[:,None,3])
        # Prefer central points to avoid teaching the whole box equally.
        cx=(qboxes[:,0]+qboxes[:,2])/2; cy=(qboxes[:,1]+qboxes[:,3])/2
        central=(points[None,:,0]-cx[:,None]).abs()<((qboxes[:,2]-qboxes[:,0])[:,None]*0.30+model.config.strides[level])
        central &= (points[None,:,1]-cy[:,None]).abs()<((qboxes[:,3]-qboxes[:,1])[:,None]*0.30+model.config.strides[level])
        gtarget=(inside&central).float()
        if gtarget.sum()==0: gtarget=inside.float()
        ground_loss=ground_loss+sigmoid_focal_loss(outputs["ground_scores"][level],gtarget)
    caption_logits=outputs["caption_logits"]; caption_targets=batch["caption_ids"].to(device)[:,1:]
    caption_loss=F.cross_entropy(caption_logits.reshape(-1,caption_logits.shape[-1]),caption_targets.reshape(-1),ignore_index=0)
    total=cls_loss+reg_loss+ctr_loss+0.7*ground_loss+0.8*caption_loss
    return total,{"loss":float(total.detach()),"cls":float(cls_loss.detach()),"reg":float(reg_loss.detach()),"ctr":float(ctr_loss.detach()),"ground":float(ground_loss.detach()),"caption":float(caption_loss.detach()),"positives":positives}

def decode_level(cls,reg,ctr,stride,threshold=0.25):
    scores=torch.sigmoid(cls)*torch.sigmoid(ctr); b,classes,h,w=cls.shape
    best,labels=scores.max(dim=1); points=point_grid(h,w,stride,cls.device)
    dist=torch.exp(reg.clamp(-4,6))*stride
    boxes=torch.stack([points[:,0][None]-dist[:,0].flatten(1),points[:,1][None]-dist[:,1].flatten(1),points[:,0][None]+dist[:,2].flatten(1),points[:,1][None]+dist[:,3].flatten(1)],dim=-1)
    return best.flatten(1),labels.flatten(1),boxes
def nms(boxes,scores,labels,iou_threshold=0.5,max_det=50):
    order=torch.argsort(scores,descending=True); keep=[]
    for idx in order.tolist():
        if all(labels[idx]!=labels[k] or box_iou(boxes[idx],boxes[k])<=iou_threshold for k in keep): keep.append(idx)
        if len(keep)>=max_det: break
    return keep
def box_iou(a,b):
    x1=max(float(a[0]),float(b[0])); y1=max(float(a[1]),float(b[1])); x2=min(float(a[2]),float(b[2])); y2=min(float(a[3]),float(b[3]))
    inter=max(0,x2-x1)*max(0,y2-y1); aa=max(0,float(a[2]-a[0]))*max(0,float(a[3]-a[1])); bb=max(0,float(b[2]-b[0]))*max(0,float(b[3]-b[1]))
    return inter/max(1e-9,aa+bb-inter)
def detections_from_outputs(outputs,strides,orig_size,letterbox,threshold=0.25):
    all_scores=[]; all_labels=[]; all_boxes=[]
    for level,(cls,reg,ctr) in enumerate(outputs):
        s,l,b=decode_level(cls,reg,ctr,strides[level],threshold); all_scores.append(s[0]); all_labels.append(l[0]); all_boxes.append(b[0])
    scores=torch.cat(all_scores); labels=torch.cat(all_labels); boxes=torch.cat(all_boxes)
    mask=scores>=threshold; scores,labels,boxes=scores[mask],labels[mask],boxes[mask]
    if len(scores)==0: return []
    order=torch.argsort(scores,descending=True)[:300]; scores,labels,boxes=scores[order],labels[order],boxes[order]
    keep=nms(boxes,scores,labels); scale,pad_x,pad_y=letterbox; w,h=orig_size; result=[]
    for idx in keep:
        box=boxes[idx].detach().cpu().numpy(); x1=int(max(0,min(w-1,round((box[0]-pad_x)/scale)))); y1=int(max(0,min(h-1,round((box[1]-pad_y)/scale))))
        x2=int(max(x1+1,min(w,round((box[2]-pad_x)/scale)))); y2=int(max(y1+1,min(h,round((box[3]-pad_y)/scale)))); cid=int(labels[idx])
        result.append({"class":CLASSES[cid],"class_pt":CLASSES_PT[cid],"class_id":cid,"confidence":round(float(scores[idx]),6),"bbox":{"x_min":x1,"y_min":y1,"x_max":x2,"y_max":y2}})
    return result
def grounding_from_outputs(outputs,strides,orig_size,letterbox):
    best=(-1e9,None,None,None)
    for level,(cls,reg,ctr) in enumerate(outputs["det_outputs"]):
        _,_,boxes=decode_level(cls,reg,ctr,strides[level]); scores=outputs["ground_scores"][level][0]
        idx=int(torch.argmax(scores)); score=float(torch.sigmoid(scores[idx]))
        if score>best[0]: best=(score,boxes[0,idx],level,idx)
    score,box,level,idx=best; scale,pad_x,pad_y=letterbox; w,h=orig_size; box=box.detach().cpu().numpy()
    x1=int(max(0,min(w-1,round((box[0]-pad_x)/scale)))); y1=int(max(0,min(h-1,round((box[1]-pad_y)/scale)))); x2=int(max(x1+1,min(w,round((box[2]-pad_x)/scale)))); y2=int(max(y1+1,min(h,round((box[3]-pad_y)/scale))))
    return {"confidence":round(score,6),"bbox":{"x_min":x1,"y_min":y1,"x_max":x2,"y_max":y2}}

class EpochSampler(Sampler):
    def __init__(self,n,seed,epoch,start_step=0,batch_size=24):
        self.n=n; self.seed=seed; self.epoch=epoch; self.start=start_step*batch_size
    def __iter__(self):
        idx=list(range(self.n)); random.Random(self.seed+self.epoch*100003).shuffle(idx); return iter(idx[self.start:])
    def __len__(self): return max(0,self.n-self.start)

def atomic_torch_save(obj,path:Path):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp"); torch.save(obj,tmp); tmp.replace(path)
def make_checkpoint_zip(output_dir:Path,checkpoint:Path,tokenizer:Tokenizer,config:ModelConfig,manifest_hash:str,seed:int,elapsed:float,epoch:int,step:int,metrics:dict)->Path:
    meta={"model_name":"Metrivision-CDI1","architecture":config.architecture,"config":asdict(config),"seed":seed,"manifest_sha256":manifest_hash,"elapsed_train_seconds":elapsed,"epoch":epoch,"step":step,"metrics":metrics,"created_unix":time.time()}
    (output_dir/"checkpoint_metadata.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")
    tokenizer.save(output_dir/"tokenizer.json")
    zip_path=output_dir/"checkpoint_latest.zip"; tmp=output_dir/"checkpoint_latest.zip.tmp"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        z.write(checkpoint,"checkpoint_latest.pt"); z.write(output_dir/"checkpoint_metadata.json","checkpoint_metadata.json"); z.write(output_dir/"tokenizer.json","tokenizer.json")
    tmp.replace(zip_path); return zip_path
def compress_state(obj):
    if isinstance(obj,torch.Tensor) and obj.is_floating_point() and obj.numel()>1024:
        return {"__fp16__":obj.detach().cpu().half()}
    if isinstance(obj,dict): return {k:compress_state(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)): return [compress_state(v) for v in obj]
    return obj
def decompress_state(obj):
    if isinstance(obj,dict) and set(obj)=={"__fp16__"}: return obj["__fp16__"].float()
    if isinstance(obj,dict): return {k:decompress_state(v) for k,v in obj.items()}
    if isinstance(obj,list): return [decompress_state(v) for v in obj]
    return obj
def save_checkpoint(output_dir,model,optimizer,scheduler,scaler,tokenizer,manifest_hash,seed,elapsed,epoch,step,metrics,best=False,drive_dir:Path|None=None):
    state={"model":model.state_dict(),"optimizer":compress_state(optimizer.state_dict()),"scheduler":scheduler.state_dict(),"scaler":scaler.state_dict() if scaler else None,
           "epoch":epoch,"step":step,"elapsed_train_seconds":elapsed,"metrics":metrics,"config":asdict(model.config),"tokenizer_vocab":tokenizer.vocab,"manifest_sha256":manifest_hash,"seed":seed,
           "rng_state":{"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state()}}
    path=output_dir/"checkpoint_latest.pt"; atomic_torch_save(state,path)
    atomic_torch_save({"model":model.state_dict(),"config":asdict(model.config),"tokenizer_vocab":tokenizer.vocab,"epoch":epoch,"step":step,"elapsed_train_seconds":elapsed},output_dir/"checkpoint_weights_only.pt")
    if best: shutil.copy2(path,output_dir/"checkpoint_best.pt")
    zip_path=make_checkpoint_zip(output_dir,path,tokenizer,model.config,manifest_hash,seed,elapsed,epoch,step,metrics)
    if drive_dir:
        try:
            drive_dir.mkdir(parents=True,exist_ok=True); shutil.copy2(zip_path,drive_dir/"checkpoint_latest.zip"); shutil.copy2(output_dir/"checkpoint_weights_only.pt",drive_dir/"checkpoint_weights_only.pt")
            if best: shutil.copy2(output_dir/"checkpoint_best.pt",drive_dir/"checkpoint_best.pt")
        except Exception as exc: print(f"Aviso: nao consegui copiar checkpoint para Drive: {exc}",flush=True)
    print(f"Checkpoint salvo epoca={epoch} passo={step} elapsed={elapsed/3600:.2f}h zip={zip_path} ({zip_path.stat().st_size/1e6:.1f} MB)",flush=True)
    return path
def find_resume_checkpoint(explicit:str|None,output_dir:Path,drive_dir:Path|None)->Path|None:
    candidates=[]
    env=os.environ.get("CHECKPOINT_PATH") or os.environ.get("RESUME_CHECKPOINT")
    if explicit: candidates.append(Path(explicit).expanduser())
    if env: candidates.append(Path(env).expanduser())
    if drive_dir: candidates += [drive_dir/"checkpoint_latest.zip",drive_dir/"checkpoint_latest.pt"]
    candidates += [Path("/content/checkpoint_latest.zip"),Path("/content/checkpoint_latest.pt"),output_dir/"checkpoint_latest.zip",output_dir/"checkpoint_latest.pt"]
    # Manual upload in Colab usually lands in /content with a browser-chosen name.
    candidates += sorted(Path("/content").glob("*checkpoint*.zip")) if Path("/content").exists() else []
    for cand in candidates:
        if cand and cand.exists() and cand.stat().st_size>0: return cand
    return None
def download_resume_url(url:str|None,output_dir:Path)->Path|None:
    url=url or os.environ.get("CHECKPOINT_URL") or os.environ.get("RESUME_CHECKPOINT_URL")
    if not url: return None
    dest=output_dir/"checkpoint_downloaded.zip"; print(f"Baixando checkpoint de retomada: {url}",flush=True); return download_file(url,dest)
def load_checkpoint(path:Path,output_dir:Path,device):
    if path.suffix.lower()==".zip":
        extract=output_dir/"resume_extracted"; extract.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(path) as z: z.extractall(extract)
        pt=extract/"checkpoint_latest.pt"
        if not pt.exists():
            pts=list(extract.rglob("*.pt"))
            if not pts: raise RuntimeError("Zip de checkpoint sem .pt")
            pt=pts[0]
        path=pt
    try:
        return torch.load(path,map_location=device,weights_only=False)
    except TypeError:
        return torch.load(path,map_location=device)

def train_model(args,records,tokenizer,output_dir:Path,data_dir:Path):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config=ModelConfig(vocab_size=len(tokenizer.vocab),input_size=args.image_size)
    model=MultimodalDetector(config).to(device)
    if device.type=="cuda": model=model.to(memory_format=torch.channels_last)
    params=assert_parameter_budget(model) if not args.smoke_test else count_parameters(model)
    print(f"Dispositivo={device} parametros={params:,} vocab={len(tokenizer.vocab)}",flush=True)
    train_records=[r for r in records if r["split"]=="train"]; val_records=[r for r in records if r["split"]=="val"]
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.05,betas=(0.9,0.95))
    total_steps=max(1,math.ceil(len(train_records)/args.batch)*args.epochs)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=args.lr,total_steps=total_steps,pct_start=0.05,anneal_strategy="cos")
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    manifest_hash=sha256_file(data_dir/"manifest.jsonl") if (data_dir/"manifest.jsonl").exists() else ""
    drive_dir=Path(args.drive_dir).expanduser() if args.drive_dir else (Path("/content/drive/MyDrive/detector-multimodal-25m") if Path("/content/drive/MyDrive").exists() else None)
    start_epoch=0; start_step=0; elapsed_before=0.0; best_val=float("inf"); history=[]
    resume_path=download_resume_url(args.checkpoint_url,output_dir) or find_resume_checkpoint(args.resume,output_dir,drive_dir)
    if resume_path and not args.no_resume:
        print(f"Retomando checkpoint portatil: {resume_path}",flush=True); state=load_checkpoint(resume_path,output_dir,device)
        model.load_state_dict(state["model"])
        if state.get("optimizer"): optimizer.load_state_dict(decompress_state(state["optimizer"]))
        if state.get("scheduler"): scheduler.load_state_dict(state["scheduler"])
        if scaler and state.get("scaler"): scaler.load_state_dict(state["scaler"])
        start_epoch=int(state.get("epoch",0)); start_step=int(state.get("step",0)); elapsed_before=float(state.get("elapsed_train_seconds",0))
        history=state.get("metrics",{}).get("history",[]) if isinstance(state.get("metrics"),dict) else []
        print(f"Retomada epoca={start_epoch} passo={start_step} tempo acumulado={elapsed_before/3600:.2f}h",flush=True)
    budget_seconds=args.time_budget_hours*3600
    session_start=time.time(); last_emergency=time.time(); global_step=start_epoch*math.ceil(len(train_records)/args.batch)+start_step
    stop_reason="epochs_complete"
    for epoch in range(start_epoch,args.epochs):
        epoch_start_step=start_step if epoch==start_epoch else 0
        dataset=MultimodalDataset(train_records,data_dir,tokenizer,args.image_size,True,args.seed)
        sampler=EpochSampler(len(dataset),args.seed,epoch,epoch_start_step,args.batch)
        loader=DataLoader(dataset,batch_size=args.batch,sampler=sampler,num_workers=args.workers,pin_memory=device.type=="cuda",collate_fn=collate,persistent_workers=args.workers>0,drop_last=False)
        model.train(); totals=collections.Counter(); batches=0; epoch_t0=time.time()
        for local_step,batch in enumerate(loader):
            step=epoch_start_step+local_step
            elapsed=elapsed_before+(time.time()-session_start)
            if elapsed>=budget_seconds:
                stop_reason="time_budget"; break
            images=batch["images"].to(device,non_blocking=True)
            if device.type=="cuda": images=images.to(memory_format=torch.channels_last)
            query_ids=batch["query_ids"].to(device,non_blocking=True); caption_ids=batch["caption_ids"].to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",enabled=device.type=="cuda"):
                outputs=model(images,query_ids,caption_ids); loss,parts=compute_losses(model,outputs,batch)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(optimizer); scaler.update(); scheduler.step(); global_step+=1; batches+=1
            for k,v in parts.items(): totals[k]+=v
            if local_step%50==0:
                elapsed=elapsed_before+(time.time()-session_start)
                print(f"epoca {epoch+1}/{args.epochs} passo {step}/{math.ceil(len(train_records)/args.batch)} loss={parts['loss']:.4f} cls={parts['cls']:.3f} ground={parts['ground']:.3f} caption={parts['caption']:.3f} elapsed_total={elapsed/3600:.2f}h restante={max(0,budget_seconds-elapsed)/3600:.2f}h",flush=True)
            if time.time()-last_emergency>=args.emergency_checkpoint_minutes*60:
                elapsed=elapsed_before+(time.time()-session_start)
                save_checkpoint(output_dir,model,optimizer,scheduler,scaler,tokenizer,manifest_hash,args.seed,elapsed,epoch,step+1,{"history":history,"last_parts":parts},False,drive_dir)
                last_emergency=time.time()
            if args.max_steps and global_step>=args.max_steps:
                stop_reason="max_steps"; break
        elapsed=elapsed_before+(time.time()-session_start)
        avg={k:(v/max(1,batches)) for k,v in totals.items()}; avg.update({"epoch":epoch+1,"seconds":time.time()-epoch_t0,"elapsed_total_seconds":elapsed})
        # Quick validation loss on a bounded slice protects time budget.
        val_loss=quick_validation(model,val_records,data_dir,tokenizer,args,device) if val_records and not args.smoke_test else avg.get("loss",0)
        avg["val_loss"]=val_loss; history.append(avg); print(f"Fim epoca {epoch+1}: {avg}",flush=True)
        is_best=val_loss<best_val; best_val=min(best_val,val_loss)
        next_epoch=epoch+1 if stop_reason=="epochs_complete" and batches>=math.ceil(len(train_records)/args.batch)-epoch_start_step else epoch
        next_step=0 if next_epoch>epoch else min(math.ceil(len(train_records)/args.batch),epoch_start_step+batches)
        save_checkpoint(output_dir,model,optimizer,scheduler,scaler,tokenizer,manifest_hash,args.seed,elapsed,next_epoch,next_step,{"history":history,"best_val_loss":best_val,"stop_reason":stop_reason},is_best,drive_dir)
        start_step=0
        if stop_reason!="epochs_complete" or elapsed>=budget_seconds:
            if elapsed>=budget_seconds: stop_reason="time_budget"
            break
    metrics={"parameters":params,"history":history,"best_val_loss":best_val,"stop_reason":stop_reason,"elapsed_train_seconds":elapsed_before+(time.time()-session_start),"time_budget_hours":args.time_budget_hours}
    (output_dir/"training_metrics.json").write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding="utf-8")
    return model,metrics

@torch.no_grad()
def quick_validation(model,records,data_dir,tokenizer,args,device,max_batches=30):
    model.eval(); dataset=MultimodalDataset(records[:args.batch*max_batches],data_dir,tokenizer,args.image_size,False,args.seed)
    loader=DataLoader(dataset,batch_size=args.batch,shuffle=False,num_workers=min(2,args.workers),collate_fn=collate); losses=[]
    for batch in loader:
        images=batch["images"].to(device); outputs=model(images,batch["query_ids"].to(device),batch["caption_ids"].to(device)); loss,_=compute_losses(model,outputs,batch); losses.append(float(loss))
    model.train(); return float(np.mean(losses)) if losses else float("inf")

@torch.no_grad()
def evaluate(model,records,data_dir,tokenizer,args,output_dir:Path):
    device=next(model.parameters()).device; model.eval()
    test=[r for r in records if r["split"]=="test"][:args.eval_images]
    dataset=MultimodalDataset(test,data_dir,tokenizer,args.image_size,False,args.seed)
    loader=DataLoader(dataset,batch_size=max(1,min(args.batch,16)),shuffle=False,num_workers=min(2,args.workers),collate_fn=collate)
    predictions=[]; ground_results=[]; examples=[]; json_valid=0; json_total=0
    for batch in loader:
        images=batch["images"].to(device)
        with torch.amp.autocast("cuda",enabled=device.type=="cuda"):
            outputs=model(images,batch["query_ids"].to(device),None)
        for i,rec in enumerate(batch["records"]):
            single={k:(v[i:i+1] if isinstance(v,torch.Tensor) else [(a[i:i+1],b[i:i+1],c[i:i+1]) for a,b,c in v] if k=="det_outputs" else [x[i:i+1] for x in v] if k=="ground_scores" else v) for k,v in outputs.items() if k in ("det_outputs","ground_scores")}
            dets=detections_from_outputs(single["det_outputs"],model.config.strides,batch["orig_sizes"][i],batch["letterboxes"][i],0.25)
            predictions.append({"image_id":rec["image_id"],"detections":dets,"ground_truth":rec["objects"]})
            ground=grounding_from_outputs(single,model.config.strides,batch["orig_sizes"][i],batch["letterboxes"][i])
            # Query target in original pixels is recovered from the first stored query only approximately in eval;
            # exact target is stored in record queries and matched by class when possible.
            matched=[q for q in rec.get("queries",[]) if q["text"]==batch["query_texts"][i]]
            target=matched[0]["bbox"] if matched else rec["objects"][0]["bbox"]
            iou=box_iou([ground["bbox"][k] for k in ("x_min","y_min","x_max","y_max")],[target[k] for k in ("x_min","y_min","x_max","y_max")])
            ground_results.append({"image_id":rec["image_id"],"query":batch["query_texts"][i],"iou":iou,"hit":iou>=0.5,"prediction":ground,"target":target})
    # Detection metrics at IoU 0.50, greedy matching by confidence.
    tp=fp=fn=0; per_class=collections.defaultdict(lambda:[0,0,0])
    for pred in predictions:
        gt=list(pred["ground_truth"]); used=set()
        for det in sorted(pred["detections"],key=lambda x:-x["confidence"]):
            best=None; best_iou=0
            for j,obj in enumerate(gt):
                if j in used or obj["class_id"]!=det["class_id"]: continue
                iou=box_iou([det["bbox"][k] for k in ("x_min","y_min","x_max","y_max")],[obj["bbox"][k] for k in ("x_min","y_min","x_max","y_max")])
                if iou>best_iou: best_iou=iou; best=j
            if best is not None and best_iou>=0.5: tp+=1; per_class[det["class_id"]][0]+=1; used.add(best)
            else: fp+=1; per_class[det["class_id"]][1]+=1
        missed=len(gt)-len(used); fn+=missed
        for j,obj in enumerate(gt):
            if j not in used: per_class[obj["class_id"]][2]+=1
    precision=tp/max(1,tp+fp); recall=tp/max(1,tp+fn)
    aps=[]
    for cid,(ctp,cfp,cfn) in per_class.items():
        if ctp+cfn>0: aps.append(ctp/max(1,ctp+cfp+cfn))
    map50=float(np.mean(aps)) if aps else 0.0
    for rec in test[:20]:
        item=MultimodalDataset([rec],data_dir,tokenizer,args.image_size,False,args.seed)[0]
        image=item["image"][None].to(device)
        caption=model.generate_text(image,tokenizer,"<caption>",40); js=model.generate_text(image,tokenizer,"<json>",64)
        json_total+=1
        try: json.loads(js); json_valid+=1
        except Exception: pass
        examples.append({"image_id":rec["image_id"],"reference_caption":rec["caption"],"generated_caption":caption,"generated_json_text":js,"structured_json_ground_truth":rec["structured_json"]})
    metrics={"eval_images":len(test),"detection":{"mAP50_simple":map50,"precision_iou50":precision,"recall_iou50":recall,"tp":tp,"fp":fp,"fn":fn},
             "grounding":{"mean_iou":float(np.mean([x["iou"] for x in ground_results])) if ground_results else 0,"hit_rate_iou50":float(np.mean([x["hit"] for x in ground_results])) if ground_results else 0},
             "caption_examples":examples,"json_generated_valid_rate":json_valid/max(1,json_total),"grounding_examples":ground_results[:50]}
    (output_dir/"evaluation.json").write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding="utf-8")
    return metrics

def annotate(image:Image.Image,detections):
    im=image.copy(); draw=ImageDraw.Draw(im)
    for det in detections:
        b=det["bbox"]; draw.rectangle([b["x_min"],b["y_min"],b["x_max"],b["y_max"]],outline=(0,255,102),width=3)
        label=f"{det['class_pt']} {det['confidence']:.2f}"; draw.rectangle([b["x_min"],max(0,b["y_min"]-18),b["x_min"]+150,max(18,b["y_min"])],fill=(0,150,60)); draw.text((b["x_min"]+4,max(1,b["y_min"]-16)),label,fill=(255,255,255))
    return im
@torch.no_grad()
def simulate_webcam(model,records,data_dir,tokenizer,args,output_dir:Path,frames=60):
    device=next(model.parameters()).device; model.eval(); test=[r for r in records if r["split"]=="test"][:frames]
    out_dir=output_dir/"webcam_anotadas"; out_dir.mkdir(parents=True,exist_ok=True); results=[]
    for i,rec in enumerate(test):
        item=MultimodalDataset([rec],data_dir,tokenizer,args.image_size,False,args.seed)[0]; image=item["image"][None].to(device)
        t0=time.time(); outputs=model(image,item["query_ids"][None].to(device),None); latency=(time.time()-t0)*1000
        dets=detections_from_outputs(outputs["det_outputs"],model.config.strides,item["orig_size"],item["letterbox"],0.25)
        ground=grounding_from_outputs(outputs,model.config.strides,item["orig_size"],item["letterbox"])
        caption=model.generate_text(image,tokenizer,"<caption>",40)
        original=Image.open(data_dir/rec["file"]).convert("RGB")
        if i<12: annotate(original,dets).save(out_dir/f"frame_{i:03d}.jpg",quality=92)
        results.append({"frame_index":i,"image_id":rec["image_id"],"source_file":rec["file"],"latency_ms":latency,"caption":caption,"detections":dets,"grounding":ground,"structured_json":{"description":caption,"objects":dets}})
    payload={"frames":len(results),"mean_latency_ms":float(np.mean([r["latency_ms"] for r in results])) if results else 0,"results":results}
    (output_dir/"webcam_simulada_resultados.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf-8"); return payload

def export_gguf(model,tokenizer,output_dir:Path):
    try:
        import gguf
    except Exception as exc:
        print(f"GGUF nao exportado, biblioteca ausente: {exc}",flush=True); return None
    path=output_dir/"metrivision-cdi1.gguf"
    writer=gguf.GGUFWriter(str(path),model.config.architecture)
    writer.add_name("Metrivision-CDI1"); writer.add_description("FCOS detector with text attention, grounding, caption and JSON generation. Custom architecture, use inference_loader.py.")
    writer.add_uint32("detector.parameters",count_parameters(model)); writer.add_uint32("detector.input_size",model.config.input_size)
    writer.add_string("detector.config_json",json.dumps(asdict(model.config))); writer.add_string("detector.classes_json",json.dumps(CLASSES)); writer.add_string("detector.tokenizer_json",json.dumps(tokenizer.vocab,ensure_ascii=False))
    for name,tensor in model.state_dict().items():
        writer.add_tensor(name,tensor.detach().cpu().numpy().astype(np.float32))
    writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close(); return path
class DetectorONNXWrapper(nn.Module):
    def __init__(self,model): super().__init__(); self.model=model
    def forward(self,image):
        _,outputs=self.model.encode_image(image); all_scores=[]; all_labels=[]; all_boxes=[]
        for level,(cls,reg,ctr) in enumerate(outputs):
            stride=self.model.config.strides[level]; scores=torch.sigmoid(cls)*torch.sigmoid(ctr); best,labels=scores.max(dim=1)
            h,w=cls.shape[-2:]; points=point_grid(h,w,stride,image.device); dist=torch.exp(reg.clamp(-4,6))*stride
            boxes=torch.stack([points[:,0][None]-dist[:,0].flatten(1),points[:,1][None]-dist[:,1].flatten(1),points[:,0][None]+dist[:,2].flatten(1),points[:,1][None]+dist[:,3].flatten(1)],dim=-1)
            all_scores.append(best.flatten(1)); all_labels.append(labels.flatten(1)); all_boxes.append(boxes)
        return torch.cat(all_scores,dim=1),torch.cat(all_labels,dim=1),torch.cat(all_boxes,dim=1)
def export_onnx(model,output_dir:Path):
    path=output_dir/"metrivision-cdi1-detector.onnx"; wrapper=DetectorONNXWrapper(model).eval().cpu()
    dummy=torch.zeros(1,3,model.config.input_size,model.config.input_size)
    try:
        torch.onnx.export(wrapper,dummy,str(path),input_names=["image"],output_names=["scores","labels","boxes"],opset_version=17,dynamo=False)
    except TypeError:
        torch.onnx.export(wrapper,dummy,str(path),input_names=["image"],output_names=["scores","labels","boxes"],opset_version=17)
    return path

def preprocess_pil(image:Image.Image,size:int):
    w,h=image.size; scale,pad_x,pad_y,nw,nh=letterbox_params(w,h,size)
    canvas=Image.new("RGB",(size,size),(114,114,114)); canvas.paste(image.resize((nw,nh),Image.Resampling.BILINEAR),(pad_x,pad_y))
    arr=np.asarray(canvas,dtype=np.float32)/255.0; arr=(arr-np.array([.485,.456,.406],dtype=np.float32))/np.array([.229,.224,.225],dtype=np.float32)
    return torch.from_numpy(arr.transpose(2,0,1)[None].copy()),(w,h),(scale,pad_x,pad_y)
@torch.no_grad()
def infer_image(model,tokenizer,image_path:str|Path,query:str|None=None,threshold:float=0.25):
    device=next(model.parameters()).device; model.eval(); image=Image.open(image_path).convert("RGB")
    tensor,orig,letterbox=preprocess_pil(image,model.config.input_size); tensor=tensor.to(device)
    query_ids=torch.tensor([tokenizer.encode(query,32,"<query>")],device=device) if query else None
    outputs=model(tensor,query_ids,None); dets=detections_from_outputs(outputs["det_outputs"],model.config.strides,orig,letterbox,threshold)
    caption=model.generate_text(tensor,tokenizer,"<caption>",48); json_text=model.generate_text(tensor,tokenizer,"<json>",64)
    result={"image":str(image_path),"image_width":orig[0],"image_height":orig[1],"description":caption,"detections":dets,
            "structured_json":{"description":caption,"image_width":orig[0],"image_height":orig[1],"objects":dets},"generated_json_text":json_text}
    if query:
        result["query"]=query; result["grounding"]=grounding_from_outputs(outputs,model.config.strides,orig,letterbox)
    return result
def load_model_weights(path:Path,device="cpu"):
    state=load_checkpoint(path,path.parent,device)
    config_data=state.get("config",{}); config=ModelConfig(**{k:(tuple(v) if k in ("widths","blocks","strides") else v) for k,v in config_data.items()}) if config_data else ModelConfig()
    tokenizer=Tokenizer(state.get("tokenizer_vocab") or SPECIALS); model=MultimodalDetector(config).to(device); model.load_state_dict(state["model"]); model.eval(); return model,tokenizer

def write_readme(output_dir:Path,metrics:dict|None=None):
    text=f"""# Metrivision-CDI1

Nome oficial do modelo multimodal de aproximadamente 25 milhoes de parametros. Nomes internos de checkpoint foram mantidos estaveis para retomada entre sessoes e contas.

Modelo basico focado em imagem, treinado do zero, com detector FCOS de 80 classes,
encoder de texto Transformer, cross-attention imagem-texto, grounding por pedido
em texto, descricao curta e geracao de JSON textual estruturado.

## Orcamento e retomada entre contas

O orcamento padrao e 8,5 horas de treino acumulado, abaixo do teto de 9 horas.
O tempo ja treinado fica salvo no checkpoint. Retomar em outra sessao ou conta
nao reinicia o orcamento.

Ordem de busca do checkpoint:

1. `--resume CAMINHO` ou variavel `CHECKPOINT_PATH`.
2. `--checkpoint-url URL` ou variavel `CHECKPOINT_URL`.
3. Drive montado em `/content/drive/MyDrive/detector-multimodal-25m/checkpoint_latest.zip`.
4. `/content/checkpoint_latest.zip` ou upload manual com nome contendo `checkpoint` em `/content`.
5. Pasta de saida atual.

`checkpoint_latest.zip` e portatil e contem modelo, otimizador, scheduler,
scaler AMP, epoca, passo, metricas, tokenizer, config, hash do manifesto,
semente e tempo acumulado. `checkpoint_weights_only.pt` e o checkpoint leve de
emergencia, so pesos e metadados essenciais, sem otimizador.

Para continuar em outra conta:

1. Baixe `checkpoint_latest.zip` da sessao anterior ou copie do Drive.
2. Na nova conta, monte o Drive ou faca upload do zip para `/content`.
3. Rode o mesmo notebook ou o mesmo comando. O dataset e reconstruido
   deterministicamente com a mesma semente e o manifesto e conferido por hash.
4. Confira no log a linha `Retomada epoca=... tempo acumulado=...h`.
5. Nao apague o zip antigo ate confirmar que a nova sessao salvou checkpoint novo.

## Dados

Dataset proprio curado a partir do COCO 2017 train oficial, minimo de 62.000
imagens unicas por `image_id` e SHA256, com objetos, legenda, consultas
diversificadas geradas de anotacoes reais e JSON estruturado. Split sem
vazamento por imagem em treino, validacao e teste.

## Limitacoes honestas

- Treino do zero em ate 9 horas numa T4 nao produz um modelo multimodal geral.
- Descricao e JSON gerados por texto podem ser curtos, repetitivos ou invalidos.
  O JSON deterministico do loader, montado das deteccoes, e a saida confiavel.
- Grounding entende pedidos simples de categoria, posicao e tamanho melhor do
  que linguagem livre complexa.
- GGUF e personalizado e nao roda direto no llama.cpp ou Ollama.
- ONNX exportado cobre a parte detectora. Texto, grounding e descricao usam o
  loader Python com PyTorch.

## Metricas desta execucao

```json
{json.dumps(metrics or {{}},indent=2,ensure_ascii=False)[:6000]}
```
"""
    (output_dir/"README_RESULTADOS.md").write_text(text,encoding="utf-8")
def create_results_zip(output_dir:Path):
    path=output_dir/"metrivision-cdi1-resultados.zip"; tmp=path.with_suffix(".zip.tmp")
    names=["checkpoint_latest.zip","checkpoint_weights_only.pt","training_metrics.json","evaluation.json","webcam_simulada_resultados.json","README_RESULTADOS.md","tokenizer.json","metrivision-cdi1.gguf","metrivision-cdi1-detector.onnx"]
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name in names:
            p=output_dir/name
            if p.exists(): z.write(p,name)
        for p in sorted((output_dir/"webcam_anotadas").glob("*.jpg")): z.write(p,f"webcam_anotadas/{p.name}")
        manifest=output_dir/"data"/"manifest.jsonl"
        if manifest.exists(): z.write(manifest,"manifest.jsonl")
    tmp.replace(path); return path

def parse_args():
    p=argparse.ArgumentParser(description="Detector multimodal 25M para Colab")
    p.add_argument("--output-dir",default="/content/detector-multimodal-25m-output")
    p.add_argument("--data-dir",default="")
    p.add_argument("--drive-dir",default="",help="Pasta no Drive montado para checkpoints")
    p.add_argument("--resume",default="",help="Checkpoint .pt ou .zip portatil")
    p.add_argument("--checkpoint-url",default="",help="URL direta de checkpoint_latest.zip")
    p.add_argument("--no-resume",action="store_true")
    p.add_argument("--total-images",type=int,default=62000)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--image-size",type=int,default=384)
    p.add_argument("--lr",type=float,default=0.0015)
    p.add_argument("--seed",type=int,default=20261229)
    p.add_argument("--time-budget-hours",type=float,default=8.5,help="Orcamento acumulado entre sessoes, maximo recomendado 8.5")
    p.add_argument("--emergency-checkpoint-minutes",type=float,default=15)
    p.add_argument("--eval-images",type=int,default=1000)
    p.add_argument("--max-steps",type=int,default=0)
    p.add_argument("--smoke-test",action="store_true")
    p.add_argument("--skip-onnx",action="store_true")
    return p.parse_args()
def main():
    args=parse_args(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.time_budget_hours>9: raise ValueError("Orcamento acima de 9h nao permitido neste pipeline")
    output_dir=Path(args.output_dir).expanduser(); output_dir.mkdir(parents=True,exist_ok=True)
    data_dir=Path(args.data_dir).expanduser() if args.data_dir else output_dir/"data"
    if args.smoke_test:
        args.total_images=24; args.epochs=1; args.batch=4; args.workers=0; args.image_size=192; args.eval_images=3; args.max_steps=1; args.time_budget_hours=0.2; args.emergency_checkpoint_minutes=0.01
    records=prepare_dataset(data_dir,args.total_images,args.seed,smoke=args.smoke_test)
    print(f"Dataset {len(records)} imagens unicas splits={collections.Counter(r['split'] for r in records)}",flush=True)
    texts=[]
    for rec in records:
        texts.append(rec["caption"]); texts.extend(q["text"] for q in rec["queries"]); texts.append(json.dumps({"description":rec["caption"],"objects":[{"class":k,"count":v} for k,v in collections.Counter(o["class"] for o in rec["objects"]).items()]}))
    vocab_size=800 if args.smoke_test else 6000
    # On resume, tokenizer in checkpoint is authoritative; train_model loads weights only if vocab matches.
    resume_candidate=download_resume_url(args.checkpoint_url,output_dir) or find_resume_checkpoint(args.resume,output_dir,Path(args.drive_dir) if args.drive_dir else None)
    tokenizer=None
    if resume_candidate and not args.no_resume:
        try:
            state=load_checkpoint(resume_candidate,output_dir,"cpu")
            if state.get("tokenizer_vocab"): tokenizer=Tokenizer(state["tokenizer_vocab"]); print("Tokenizer restaurado do checkpoint",flush=True)
        except Exception as exc: print(f"Aviso ao ler tokenizer do checkpoint: {exc}",flush=True)
    if tokenizer is None: tokenizer=Tokenizer.train(texts,vocab_size)
    tokenizer.save(output_dir/"tokenizer.json")
    model,train_metrics=train_model(args,records,tokenizer,output_dir,data_dir)
    eval_metrics=evaluate(model,records,data_dir,tokenizer,args,output_dir)
    webcam=simulate_webcam(model,records,data_dir,tokenizer,args,output_dir,frames=3 if args.smoke_test else 60)
    gguf_path=export_gguf(model,tokenizer,output_dir)
    onnx_path=None
    if not args.skip_onnx:
        try: onnx_path=export_onnx(model.cpu(),output_dir)
        except Exception as exc: print(f"ONNX nao exportado: {exc}",flush=True)
    metrics={"training":train_metrics,"evaluation":eval_metrics,"webcam":{"frames":webcam["frames"],"mean_latency_ms":webcam["mean_latency_ms"]},"gguf":str(gguf_path) if gguf_path else None,"onnx":str(onnx_path) if onnx_path else None}
    (output_dir/"metrics.json").write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding="utf-8")
    write_readme(output_dir,metrics); zip_path=create_results_zip(output_dir)
    print(json.dumps({"output_dir":str(output_dir),"results_zip":str(zip_path),"parameters":train_metrics["parameters"],"stop_reason":train_metrics["stop_reason"]},indent=2),flush=True)
    return 0
if __name__=="__main__":
    raise SystemExit(main())
