# CNN Feature Extractor and Image Classifier

**Case-study topic:** Image Classification on CIFAR-10 Dataset Using Convolutional Neural Network (CNN).

## Project outcome
This project loads the CIFAR-10 dataset, trains a custom CNN, evaluates it on the separate 10,000-image test set, and creates:
- Test accuracy and test loss
- Confusion matrix heat map
- Classification report (precision, recall and F1-score)
- Training/validation accuracy graph
- Training/validation loss graph
- Saved Keras model
- Image-upload prediction interface

The supplied case-study PDF reports **76.78% test accuracy** and **0.8545 test loss**. Training results can vary with software versions, hardware and training conditions. The program reports the actual metrics from the run; these reference values are not hard-coded or guaranteed.

## Dataset
CIFAR-10 contains 60,000 colour images of size 32 x 32 x 3:
- 50,000 training images
- 10,000 testing images
- 10 categories: airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck

TensorFlow downloads the dataset automatically the first time `train.py` runs. Internet access is required for this first download.

## CNN architecture
Input (32x32x3) -> Convolution + ReLU -> Max Pooling -> Convolution + ReLU -> Max Pooling -> Convolution + ReLU -> Flatten -> Dense (128) -> Dropout -> Softmax (10 classes).

The model uses Adam optimizer and categorical cross-entropy loss. It is configured for 15 epochs.

## Run on Windows
1. Install Python 3.10 or 3.11 (recommended for TensorFlow compatibility).
2. Extract this ZIP folder.
3. Open the extracted folder in VS Code.
4. Open Terminal > New Terminal.
5. Create and activate a virtual environment:

   ```bash
   py -3.11 -m venv venv
   venv\Scripts\activate
   ```

6. Install packages:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

7. Train and evaluate:

   ```bash
   python train.py
   ```

8. After training completes, start the image upload application:

   ```bash
   streamlit run app.py
   ```

## Output files
The `outputs` folder is created after training:
- `cnn_image_classifier.keras` - trained model
- `best_cnn_model.keras` - best validation model checkpoint
- `evaluation_summary.txt` - test metrics
- `classification_report.txt` - class-wise metrics
- `confusion_matrix.png`
- `accuracy_graph.png`
- `loss_graph.png`

## Important
The first training run may take time and requires internet to download CIFAR-10. CPU training can be slow. The image upload app expects the trained model to exist in `outputs/`. Since CIFAR-10 images are tiny, predictions on ordinary high-resolution photos should be treated as demonstrations rather than guaranteed real-world recognition.
