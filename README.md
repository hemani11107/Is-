# AI-Based Typosquatting Domain Detection System

An intelligent hybrid cybersecurity project that detects **typosquatted domains** using a combination of:

- Rule-Based Detection
- Similarity Analysis
- Machine Learning Models

Developed as an academic project for **Dayananda Sagar University (DSU), Harohalli** under the subject **Probability & Statistics**.

---

#  Project Overview

Typosquatting is a cyberattack technique where attackers create fake domains that closely resemble legitimate websites.

Examples:

| Legitimate Domain | Typosquatted Version |
|-------------------|----------------------|
| google.com        | go0gle.com           |
| amazon.com        | amaz0n.com           |
| facebook.com      | faceb00k.com         |
| paypal.com        | paypa1.com           |

These fake domains are commonly used for:

- Phishing attacks
- Credential theft
- Malware distribution
- Financial fraud

This project uses Artificial Intelligence and statistical analysis to automatically identify suspicious domains.

---

#  Features

## Hybrid Detection Engine

The system combines:

### 1. Rule-Based Detection
Detects:
- Digits inside domains
- Suspicious symbols
- Mixed uppercase patterns

### 2. Similarity Analysis
Uses:
- `difflib.SequenceMatcher`

to compare suspicious domains with known legitimate domains.

### 3. Machine Learning Models

Three ML models are trained:

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest Classifier

---

# Machine Learning Workflow

## Step 1: Dataset Generation

The system automatically generates:
- Legitimate domains
- Artificial typosquatted domains

Dataset size:
- ~2000 samples

---

## Step 2: Feature Extraction

Features used:

| Feature | Description |
|---------|-------------|
| length | Total domain length |
| digit_count | Number of digits |
| suspicious_count | Special suspicious characters |
| uppercase_count | Uppercase letters |
| sim_score | Similarity to legitimate domains |

---

## Step 3: Model Training

The dataset is:
- Split into train/test sets
- Standardized using `StandardScaler`
- Trained on multiple classifiers

---

## Step 4: Prediction Pipeline

The detection process:

```text
Input Domain
      ↓
Rule-Based Engine
      ↓
Similarity Check
      ↓
Machine Learning Models
      ↓
Final Classification
