# DeepFake Detection Dataset Instructions

## Directory Structure
To train and evaluate the deepfake detection model on real-world datasets (such as DFDC or FaceForensics++), arrange video files into the following format:

```
data/
├── train/
│   ├── real/
│   │   ├── video_01.mp4
│   │   └── ...
│   └── fake/
│       ├── video_02.mp4
│       └── ...
├── val/
│   ├── real/
│   └── fake/
└── test/
    ├── real/
    └── fake/
```

## Synthetic Sample Generator
To generate a quick demonstration dataset with synthetic audio and visual patterns for pipeline testing:
```bash
python src/generate_sample_data.py
```
