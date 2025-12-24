# HGHCL
Multimodal Heterogeneous Graph Hierarchical
Contrastive Learning with Diffusion-Enhanced
Multi-level Negative Sampling


## 📚 Datasets
| Datasets      | User  | Item | Interactions | Modality |
|---------------|-------|------|--------|---------|
| TikTok        | 9319  | 6710 | 59541  | V, A, T |
| Amazon-Baby   | 19445 | 7050 | 139110 | V, T    |
| Amazon-Sports | 35598 | 18357 | 256308 | V, T    |


## 👉 Code Structure

```
.
├── DataHandler.py
├── Main.py
├── Model.py
├── Params.py
├── README.md
├── Utils
│   ├── TimeLogger.py
│   └── Utils.py
└── Datasets
    ├── tiktok
    │   ├── audio_feat.npy
    │   ├── image_feat.npy
    │   ├── text_feat.npy
    │   ├── trnMat.pkl
    │   ├── tstMat.pkl
    │   └── valMat.pkl
    ├── baby
    │   ├── image_feat.npy
    │   ├── text_feat.npy
    │   ├── trnMat.pkl
    │   ├── tstMat.pkl
    │   └── valMat.pkl
    ├── sports
    │   ├── image_feat.npy
    │   ├── text_feat.npy
    │   ├── trnMat.pkl
    │   ├── tstMat.pkl
    │   └── valMat.pkl
    └── README.md
    
```