# Smart Waste Classifier
An end-to-end computer vision project: classify a photo of a waste item into one of 9 categories with deep learning. It compares a CNN built from scratch against two transfer-learning models, explains the predictions with Grad-CAM, and ships the result as a small web app.

**Live demo:** [Open the App](https://waste-classification-cnn-mnu6zylj9tt2trrytvwmd4.streamlit.app/)
> The demo app sleeps when nobody has visited for a while. If you see a sleep screen, click the button to wake it up (takes 1-2 minutes).
>
> ![App screenshot](assets/web_app_screenshot.png)

## Why this problem

Sorting waste correctly is slow and error-prone when done by hand. An image classifier can support automatic sorting, recycling and waste-audit tools. This project shows the full path from raw images to a working app, including the part that is often skipped: checking whether a model can actually be trusted.

## What this project covers

- Exploring the dataset: class balance, image sizes, corrupted-file check
- A stratified 70 / 15 / 15 train / validation / test split, shared by all models
- Data augmentation, applied to training images only
- Three models trained under the same conditions:
  - a custom 4-block CNN built from scratch (baseline)
  - ResNet50 (ImageNet transfer learning, frozen base)
  - MobileNetV2 (ImageNet transfer learning, frozen base)
- Evaluation with accuracy, macro F1, per-class report and confusion matrices
- Overfitting and underfitting analysis using learning curves
- Grad-CAM heatmaps to see what the model actually looks at
- A Streamlit app: upload an image, choose a model, get a prediction


## Key findings

- **Transfer learning clearly beats training from scratch** on a small dataset.
- **The custom CNN underfits and trains unstably.** When it is unsure, it tends to predict "Plastic".
- **ResNet50 generalizes best.** Its training and validation curves stay close together.
- **MobileNetV2 shows mild overfitting** but is much smaller and faster, so it suits mobile or edge devices.
- **Miscellaneous Trash and Glass are the hardest classes** for every model. "Miscellaneous Trash" has no fixed look by definition, and glass is often mistaken for plastic.
- Accuracy alone hides weak classes, so macro F1 and confusion matrices were used as well.

## For learners: how to follow the notebook

The notebook is written to be run one cell at a time. Each stage teaches one idea:

| Stage | What you do | Concept you learn |
|---|---|---|
| 1. Data | Download the dataset, count images per class | Class imbalance |
| 2. Inspect | Check sizes, colour modes, corrupted files | Data quality checks |
| 3. Split | Stratified train / validation / test split | Why the test set must stay untouched |
| 4. Augmentation | Random rotation, zoom, flip, brightness | Reducing overfitting |
| 5. Custom CNN | Build and train a 4-block CNN | Convolution, pooling, batch norm, dropout |
| 6. Transfer learning | Reuse ResNet50 and MobileNetV2 | Pretrained features, freezing layers |
| 7. Callbacks | EarlyStopping, ModelCheckpoint | Training without overfitting |
| 8. Evaluation | Accuracy, F1, confusion matrix | Why accuracy alone is not enough |
| 9. Diagnosis | Learning curves | Spotting overfitting and underfitting |
| 10. Explainability | Grad-CAM heatmaps | What the model really looks at |
| 11. Deployment | Streamlit app | Taking a model beyond a notebook |

### Practice challenges

1. Add stronger augmentation and check whether the train / validation gap shrinks.
2. Unfreeze the last layers of ResNet50 and fine-tune with a very small learning rate. Does the test accuracy really improve, or does the model start to overfit?
3. Handle the class imbalance with class weights and compare macro F1.
4. Try another pretrained model (for example EfficientNet) and compare it with the table above.
5. Pick one wrong prediction and use Grad-CAM to explain why the model failed.

## Dataset

[RealWaste](https://github.com/sam-single/realwaste): about 4,750 images in 9 classes (Cardboard, Food Organics, Glass, Metal, Miscellaneous Trash, Paper, Plastic, Textile Trash, Vegetation). The classes are imbalanced. Please check the dataset's own page for its license and how to cite it. The dataset is not included in this repository.

## Limitations

- The images come from a real landfill setting, so accuracy may drop on very different photos (for example a clean phone photo on a plain table).
- Some classes have few test images, so their per-class scores are noisy.
- Results vary slightly between training runs.

## Project structure

```
waste-classification-cnn/
├── notebooks/
│   └── waste_classification_training.ipynb   # data, training, evaluation, Grad-CAM
├── app/
│   ├── app.py                                # Streamlit app
│   └── requirements.txt
├── models/                                   # trained models (.keras)
├── .streamlit/
│   └── config.toml                           # app theme
└── README.md
```

## Run the app locally

```bash
git clone https://github.com/ronku89/waste-classification-cnn.git
cd waste-classification-cnn
pip install -r app/requirements.txt
streamlit run app/app.py
```

The models were saved with TensorFlow 2.21.0, so use the same version (it is pinned in `requirements.txt`).

## Retrain the models

Open the notebook in Google Colab, switch the runtime to GPU and run the cells from top to bottom. The notebook downloads the dataset automatically.

## Tech stack

Python, TensorFlow / Keras, scikit-learn, pandas, matplotlib, seaborn, OpenCV, Streamlit, Google Colab


## Author

Ronak Patidar
[LinkedIn](www.linkedin.com/in/ronak-patidar101) | [GitHub](https://github.com/ronku89)
