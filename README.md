# 👕 Fashion Product Image Classifier: Python + Deep Learning (CNN)

**Project 6 of 10 · Data Analytics Portfolio**

A Convolutional Neural Network that **automatically categorises fashion product photos** for an online marketplace. It also decides **which predictions are confident enough to auto-tag** and which go to a human reviewer.

| | |
|---|---|
| **Tools** | Python · TensorFlow 2.22 / Keras 3 · NumPy · pandas · scikit-learn (metrics) · matplotlib · seaborn |
| **Data** | **Real** Fashion-MNIST by Zalando Research: 70,000 product images, 10 classes |
| **Best model** | Improved CNN: **92.42% test accuracy**, 32% fewer errors than a dense neural network |
| **Outputs** | Executed notebook · 3 trained models (`.keras`) · `train.py` · `predict.py` · 8 charts · 12-slide deck |

---

## 1. Business problem
Sellers on a fashion marketplace upload thousands of product photos a day and often choose the wrong category. A sneaker listed as "Sandal" never shows up in sneaker searches, so sales are lost, and manual checking doesn't scale.

**Goal:** auto-tag product images with a CNN, and keep **≥ 99% accuracy on everything that is auto-tagged** by sending uncertain images to human review.

## 2. Dataset
**Fashion-MNIST** ([github.com/zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist), MIT licence; also on Kaggle as *"Fashion MNIST"*). This is **real data**, not synthetic. The four original `.gz` files are included in `data/raw/`.

| | |
|---|---|
| Images | 60,000 train + 10,000 test, 28×28 grayscale |
| Classes | T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot |
| Balance | 7,000 per class, perfectly balanced |
| Our split | 54,000 train / 6,000 validation (stratified) / 10,000 test (used once) |

## 3. Actions taken
1. **Explored** samples and average images per class. Shirt, T-shirt, Pullover and Coat share almost identical outlines, so we expected most errors there.
2. **Preprocessed:** scaled pixels to [0, 1], added a channel axis, and made a stratified 10% validation split.
3. **Built three models** to show why each design choice matters:

| Model | Architecture | Parameters |
|---|---|---|
| Dense ANN (baseline) | Flatten → Dense 256 → Dense 128 (+ Dropout) | 235,146 |
| Simple CNN | Conv32 → Pool → Conv64 → Pool → Dense 128 | 421,642 |
| **Improved CNN** | Augmentation (shift ±8%, horizontal flip) → 2 VGG-style blocks (Conv-BN-ReLU-Conv-Pool-Dropout) → Dense 128 → Dropout 0.4 | 468,106 |

4. **Trained** with Adam, `EarlyStopping` (patience 3, restores best weights) and `ReduceLROnPlateau`. CPU training times: 0.7 / 1.7 / 16 minutes.
5. **Evaluated** on the 10,000 test images: accuracy, per-class precision/recall/F1, confusion matrix, and a gallery of the most confident mistakes.
6. **Chose a confidence threshold** for automatic tagging (accuracy vs coverage curve).
7. **Explained** the predictions with **Grad-CAM** heatmaps.

## 4. Results / project outcomes

| Model | Test accuracy | Errors per 1,000 | CPU ms/image |
|---|---|---|---|
| Dense ANN | 88.90% | 111 | 0.03 |
| Simple CNN | 91.38% | 86 | 0.07 |
| **Improved CNN** | **92.42%** | **76** | 0.26 |

**Per-class F1 (improved CNN):** Bag 0.991 · Trouser 0.989 · Sandal 0.985 · Ankle boot 0.971 · Sneaker 0.969 · Dress 0.922 · Pullover 0.890 · T-shirt 0.876 · Coat 0.872 · **Shirt 0.779**

**Key findings**
1. **Convolutions matter:** moving from a dense network to a CNN cut errors by 23%. Adding BatchNorm, Dropout and augmentation brought the total reduction to **32%**.
2. **Regularisation works:** the simple CNN overfits (train accuracy 4.6 points above validation), while the improved CNN's validation accuracy stays above training.
3. **Shirts are the hard case:** the top confusions are T-shirt ↔ Shirt (92 each way), Coat → Shirt (70) and Pullover → Shirt (62). At 28×28 these garments look almost the same.
4. **Many "mistakes" are label noise:** the most confident errors include images that look like the predicted class (for example, "T-shirts" that are clearly dresses).
5. **Automation sweet spot:** at confidence **≥ 0.94**, **76% of images are auto-tagged at 99.1% accuracy**; the remaining 24% go to human review.
6. **Grad-CAM** shows the model focuses on the garment itself (necklines, legs, soles, bag body and handle), not the background.

## 5. Recommendations
| # | Recommendation | Evidence |
|---|---|---|
| 1 | **Deploy with a confidence gate:** auto-tag at ≥ 0.94 and queue the rest for review | 76% automated at 99.1% accuracy |
| 2 | **Fix shirts with data, not just a bigger model:** higher-resolution colour photos, more Shirt/T-shirt examples, relabel ambiguous items | Shirt F1 0.78; label noise visible in the error gallery |
| 3 | **Upgrade with transfer learning** (MobileNetV3 / EfficientNet) on real 224×224 catalogue photos | Standard next step beyond 28×28 |
| 4 | **Monitor in production:** share sent to review, reviewer overrides; retrain when overrides rise | Keeps the 99% promise honest |

## 6. How to run
```bash
pip install -r requirements.txt

# train all three models (≈18 min on CPU, ≈2 min on a Colab GPU)
cd src && python train.py

# classify product photos (any size; white backgrounds are inverted automatically)
python predict.py ../my_photos/sneaker.jpg ../my_photos/bag.png
python predict.py --demo          # 8 random test images

# notebook (loads the saved models; set RETRAIN = True to train inside it)
jupyter notebook notebooks/fashion_cnn_classifier.ipynb
```
Example `--demo` output:
```
# 2628  true=T-shirt/top  pred=Shirt        52.7%  HUMAN REVIEW
# 4939  true=Bag          pred=Bag          100.0%  AUTO-TAG
```

## 7. Project structure
```
Project06_Fashion_CNN_Classifier/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/*.gz                   ← original Fashion-MNIST files (Zalando, MIT licence)
│   └── key_results.json
├── notebooks/fashion_cnn_classifier.ipynb   ← executed, 9 sections
├── models/
│   ├── ann.keras, cnn_simple.keras, cnn_improved.keras
│   └── *_history.json             ← training curves
├── src/
│   ├── fashion.py                 ← data loading + 3 architectures
│   ├── train.py                   ← training script
│   ├── predict.py                 ← inference + auto-tag / review policy
│   ├── build_notebook.py
│   └── build_ppt.js
├── images/                        ← 8 charts (samples, curves, confusion matrix, Grad-CAM, …)
└── presentation/Fashion_CNN_Classifier_Presentation.pptx
```

## 8. Limitations
* 28×28 grayscale is far simpler than real catalogue photos, so expect a drop on real uploads until the model is fine-tuned on them.
* Trained on CPU with a 14-epoch cap. The improved CNN was still improving slightly, so more epochs on a GPU would likely add a few tenths of a percent.
* Models were saved with Keras 3.16 / TensorFlow 2.22. Load them with Keras 3.

## 9. Resume bullet
> Built a CNN image classifier (TensorFlow/Keras) on 70K Fashion-MNIST product images, reaching 92.4% test accuracy (32% fewer errors than a dense network) with BatchNorm, Dropout and data augmentation. Designed a confidence-gated auto-tagging policy (76% of images automated at 99.1% accuracy) and explained predictions with Grad-CAM.
