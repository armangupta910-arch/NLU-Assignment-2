# NLU Assignment 2

This repository contains two problems: Problem 1 focuses on dataset preparation and analysis, while Problem 2 implements neural network models for name generation.

---

## Problem 1: Dataset Preparation & Analysis

### Description
Problem 1 handles dataset preparation including text processing, document splitting, stopword removal, and text visualization using techniques like PCA and t-SNE.

### Running Problem 1

Simply run the following command from the root directory:

```bash
python3 problem_1/problem_1.py
```

---

## Problem 2: Name Generation with Neural Networks

### Description
Problem 2 trains and evaluates multiple neural network architectures for generating names:
- **VanillaRNN**: Standard RNN model
- **BidirectionalLSTM (BLSTM)**: Bidirectional LSTM for better context understanding
- **RNNWithAttention**: RNN with attention mechanism

### Running Problem 2

Navigate to the problem_2 directory and follow these steps:

#### Step 1: Train the Models
```bash
cd problem_2
python3 train.py
```
This will train all three model architectures and save the trained models as `.pt` files.

#### Step 2: Generate Names
```bash
python3 generate.py
```
This will generate names using the trained models and save outputs to files like `generated_rnn.txt`, `generated_blstm.txt`, and `generated_attn.txt`.

#### Step 3: Evaluate the Models
```bash
python3 evaluate.py
```
This will evaluate the generated names and provide performance metrics.

---

## File Structure

```
├── README.md
├── problem_1/
│   ├── problem_1.py
│   └── dataset_p1/
│       └── corpus.txt
└── problem_2/
    ├── train.py
    ├── generate.py
    ├── evaluate.py
    ├── models.py
    ├── data_utils.py
    ├── TrainingNames.txt
    ├── VanillaRNN.pt
    ├── BLSTM.pt
    ├── RNNAttention.pt
    ├── generated_rnn.txt
    ├── generated_blstm.txt
    └── generated_attn.txt
```

---

## Requirements

Make sure you have the necessary Python packages installed. The common dependencies include:
- PyTorch
- NumPy
- Scikit-learn
- Matplotlib
- WordCloud

Install them using:
```bash
pip install torch numpy scikit-learn matplotlib wordcloud
```

---

## Notes

- Problem 2 uses GPU if available (CUDA), otherwise falls back to CPU
- Trained models are saved in the `problem_2/` directory and can be reused without retraining
- Generated outputs are saved as text files in the `problem_2/` directory
