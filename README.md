# CECS456-final-project

This project uses deep learning to classify images as real or AI-generated using the CIFAKE dataset. We train and compare a Custom CNN and a fine-tuned ResNet18 model, and evaluate their robustness against Gaussian Blur and JPEG Compression.

Dataset

CIFAKE: Real and AI-Generated Synthetic Images

Dataset: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

The dataset contains 120,000 images (60,000 REAL and 60,000 FAKE). We use:
    - Training: 80,000 images
    - Validation: 20,000 images
    - Testing: 20,000 images

Models

    - Custom CNN: Three convolutional layers with ReLU, MaxPooling, and Dropout.
    - ResNet18: ImageNet-pretrained ResNet18 with fine-tuning of the final residual block and classification layer.
    - Both models were trained for 5 epochs using PyTorch.

Installation

Create and activate a Python virtual environment:
    - python3 -m venv .venv
    - source .venv/bin/activate
    - pip install -r requirements.txt

Running the Project

1. Train the models

    - python src/train.py
    - python src/train_resnet.py

2. Evaluate the models

    - python src/evaluate.py
    - python src/evaluate_resnet.py

3. Run robustness experiments

    - python src/robustness.py

The ResNet18 evaluation script also evaluates Gaussian Blur and JPEG Compression.

4. Generate visualizations

    - python src/visualize.py
    - python src/visualize_resnet.py
    - python src/compare.py

Run the training scripts before evaluation because the model weights are not included in the repository.

Results

    Condition -> Custom CNN Accuracy -> ResNet18 Accuracy
    Original -> 94.47% -> 97.25%
    Gaussian Blur -> 66.85% -> 68.84%
    JPEG Compression -> 90.29% -> 93.43%

ResNet18 achieved higher accuracy under all three conditions. However, Gaussian Blur significantly reduced the performance of both models.
Additional results, including F1 scores, ROC-AUC, confusion matrices, training curves, and prediction examples, are available in the results/ folder.

References

    CIFAKE Dataset: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
    PyTorch: https://pytorch.org/
    ResNet: He et al., Deep Residual Learning for Image Recognition (2016). https://arxiv.org/abs/1512.03385