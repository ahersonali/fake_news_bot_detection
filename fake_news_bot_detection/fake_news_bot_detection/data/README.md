# 📂 Data Directory

Place your training datasets here.

## Recommended Free Datasets

1. **ISOT Fake News Dataset** — https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
2. **Kaggle Fake News** — https://www.kaggle.com/c/fake-news
3. **FakeNewsNet** — https://github.com/KaiDMML/FakeNewsNet

## Required CSV Format

```csv
title,text,label
"Article Headline Here","Full article body text...",0
"SHOCKING: Fake headline!!!","Sensational content...",1
```

- `label = 0` → Real news
- `label = 1` → Fake news
