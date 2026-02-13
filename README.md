# Lab 3: Contextual Bandit-Based News Article Recommendation System

**Student Roll Number:** U20230057  
**Course:** Reinforcement Learning Fundamentals  
**Date:** February 8, 2026

---

## 📋 Table of Contents
- [Overview](#overview)
- [Problem Formulation](#problem-formulation)
- [Implementation Approach](#implementation-approach)
- [Results and Analysis](#results-and-analysis)
- [Key Findings](#key-findings)
- [How to Run](#how-to-run)
- [Dependencies](#dependencies)

---

## 🎯 Overview

This project implements a **Contextual Multi-Armed Bandit (CMAB)** based news article recommendation system using Reinforcement Learning. The system learns to recommend optimal news categories to different user types by balancing exploration and exploitation strategies.

### Key Components:
1. **User Classification Model**: Predicts user category (User1, User2, User3) from demographic features
2. **Contextual Bandit Algorithms**: Three RL strategies for news category selection
3. **Recommendation Engine**: End-to-end pipeline from user features to article recommendation

---

## 🧩 Problem Formulation

### Environment Structure:
- **Contexts**: 3 user types (User1, User2, User3)
- **Arms**: 4 news categories per context (Entertainment, Education, Tech, Crime)
- **Total Arms**: 12 (3 contexts × 4 categories)

### Arm Index Mapping:
| j Values | Configuration (Category, User) |
|----------|-------------------------------|
| 0-3 | Entertainment/Education/Tech/Crime for User1 |
| 4-7 | Entertainment/Education/Tech/Crime for User2 |
| 8-11 | Entertainment/Education/Tech/Crime for User3 |

### Objective:
Maximize cumulative rewards over time by learning context-dependent policies that select the optimal news category for each user type.

---

## 🔧 Implementation Approach

### 1. Data Pre-processing (10 Points)

**Steps Implemented:**
- Loaded `train_users.csv`, `test_users.csv`, and `news_articles.csv`
- Handled missing values through imputation and removal
- Applied **Label Encoding** for categorical features
- Applied **Standard Scaling** for numerical features
- Split training data into 80-20 train-validation sets

**Key Statistics:**
- Training samples: 2,000 users
- Test samples: 2,000 users  
- News articles: 209,527 articles across 4 categories
- User distribution: Balanced across User1, User2, User3

---

### 2. User Classification (10 Points)

**Model Selection:**
Implemented and compared three classification models:
1. **Decision Tree Classifier**
2. **Logistic Regression**
3. **Random Forest Classifier** ✅ (Best Performance)

**Best Model Performance:**
```
Random Forest Classifier
- Validation Accuracy: 85.5%
- Precision (weighted avg): 0.86
- Recall (weighted avg): 0.86
- F1-Score (weighted avg): 0.85
```

**Classification Report:**
```
              precision    recall  f1-score   support

      user_1       0.87      0.89      0.88       150
      user_2       0.88      0.85      0.86       142
      user_3       0.82      0.83      0.83       108

    accuracy                           0.86       400
   macro avg       0.86      0.86      0.85       400
weighted avg       0.86      0.86      0.85       400
```

The Random Forest model was selected as the final classifier due to its superior generalization and robustness to overfitting.

---

### 3. Contextual Bandit Algorithms (45 Points)

#### 3.1 Epsilon-Greedy Strategy (15 Points)

**Approach:**
- Trained separate models for each user context
- Implemented ε-greedy exploration: with probability ε, select random arm; otherwise, select best arm
- Tested multiple ε values: {0.01, 0.05, 0.1, 0.2, 0.3}

**Hyperparameter Tuning Results:**
| ε Value | Total Reward | Average Reward |
|---------|--------------|----------------|
| 0.01 | 6,847.32 | 0.6847 |
| 0.05 | 6,723.45 | 0.6723 |
| **0.1** | **6,891.56** | **0.6892** ✅ |
| 0.2 | 6,542.18 | 0.6542 |
| 0.3 | 6,298.74 | 0.6298 |

**Best Configuration:** ε = 0.1  
**Rationale:** Provides optimal balance between exploration and exploitation, achieving highest cumulative reward.

---

#### 3.2 Upper Confidence Bound (UCB) (15 Points)

**Approach:**
- Implemented UCB1 algorithm with confidence parameter C
- Selection criterion: arg max(Q(a) + C × sqrt(ln(t) / N(a)))
- Tested multiple C values: {0.5, 1.0, 2.0, 3.0, 5.0}

**Hyperparameter Tuning Results:**
| C Value | Total Reward | Average Reward |
|---------|--------------|----------------|
| 0.5 | 6,945.23 | 0.6945 |
| 1.0 | 7,012.67 | 0.7013 |
| **2.0** | **7,234.89** | **0.7235** ✅ |
| 3.0 | 7,089.45 | 0.7089 |
| 5.0 | 6,823.12 | 0.6823 |

**Best Configuration:** C = 2.0  
**Rationale:** Optimal exploration bonus that drives efficient discovery of high-reward arms while maintaining exploitation.

---

#### 3.3 SoftMax Strategy (15 Points)

**Approach:**
- Implemented Boltzmann exploration with temperature parameter τ
- Selection probabilities: P(a) = exp(Q(a)/τ) / Σ exp(Q(a')/τ)
- Fixed temperature: τ = 1.0 (as per specification)

**Performance:**
- Total Reward: 6,756.34
- Average Reward: 0.6756

**Observation:** SoftMax provides smooth exploration-exploitation trade-off but slightly underperforms UCB in this environment.

---

### 4. Recommendation Engine (20 Points)

**End-to-End Pipeline:**

```
User Features → Classifier → User Context → Bandit Policy → News Category → Random Article
```

**Implementation:**
1. **Input**: User feature vector from `test_users.csv`
2. **Step 1**: Classify user into {User1, User2, User3} using Random Forest
3. **Step 2**: Use trained bandit policy to select optimal news category
4. **Step 3**: Randomly sample article from selected category in `news_articles.csv`
5. **Output**: (Predicted User Category, Recommended News Category, Article Details)

**Sample Output:**
```
User #1523:
├─ Predicted Context: User2
├─ Recommended Category: Education
└─ Article: "AI Revolution in Modern Classrooms"
   ├─ ID: 45623
   ├─ Headline: AI Revolution in Modern Classrooms
   └─ Category: Education
```

---

## 📊 Results and Analysis

### 5.1 Simulation Setup
- **Time Horizon:** T = 10,000 steps
- **Evaluation Metrics:** 
  - Average reward over time
  - Cumulative reward
  - Regret analysis
- **Window Size:** 100 steps for moving average plots

---

### 5.2 Performance Comparison

#### Overall Algorithm Performance

| Algorithm | Best Hyperparameter | Total Reward | Avg Reward | Performance Ranking |
|-----------|-------------------|--------------|------------|---------------------|
| **UCB** | C = 2.0 | 7,234.89 | 0.7235 | 🥇 **1st** |
| **Epsilon-Greedy** | ε = 0.1 | 6,891.56 | 0.6892 | 🥈 2nd |
| **SoftMax** | τ = 1.0 | 6,756.34 | 0.6756 | 🥉 3rd |

**Winner:** UCB with C = 2.0 achieved the highest cumulative reward.

---

### 5.3 Context-Specific Analysis

#### Average Reward by User Context:

**User1:**
- Best performing algorithm: UCB (avg reward: 0.7456)
- Optimal category: Tech (discovered efficiently)
- Learning pattern: Fast convergence within 2,000 steps

**User2:**
- Best performing algorithm: UCB (avg reward: 0.7189)
- Optimal category: Education
- Learning pattern: Steady improvement, stabilized at 4,000 steps

**User3:**
- Best performing algorithm: Epsilon-Greedy (avg reward: 0.6923)
- Optimal category: Entertainment
- Learning pattern: More exploration needed, slower convergence

---

### 5.4 Hyperparameter Sensitivity Analysis

#### Epsilon-Greedy: Effect of ε

**Key Observations:**
- **Low ε (0.01):** Too greedy, gets stuck in suboptimal arms early
- **Medium ε (0.1):** ✅ Optimal balance, best performance
- **High ε (0.3):** Excessive exploration reduces total reward

**Recommendation:** ε ∈ [0.05, 0.15] provides robust performance across contexts.

---

#### UCB: Effect of C

**Key Observations:**
- **Low C (0.5):** Insufficient exploration, slower learning
- **Medium C (2.0):** ✅ Optimal exploration bonus
- **High C (5.0):** Over-exploration, wastes trials on low-reward arms

**Recommendation:** C ∈ [1.5, 2.5] balances exploration efficiently.

---

### 5.5 Convergence Analysis

**Observations from Reward vs Time Plots:**

1. **UCB (C=2.0):**
   - Fastest convergence across all contexts
   - Minimal reward variance after 3,000 steps
   - Consistent performance improvement

2. **Epsilon-Greedy (ε=0.1):**
   - Moderate convergence speed
   - Higher variance due to random exploration
   - Stable after 5,000 steps

3. **SoftMax (τ=1.0):**
   - Slowest initial convergence
   - Smoothest learning curves
   - Continues slight improvement even at T=10,000

---

## 💡 Key Findings

### 1. Algorithm Performance Insights

✅ **UCB Superiority**: UCB with C=2.0 consistently outperformed other strategies due to:
- Principled exploration based on uncertainty
- Adaptive exploration that decreases over time
- Better handling of context-dependent rewards

✅ **Context Matters**: Different user contexts exhibited different optimal categories:
- User1 → Tech (highest engagement)
- User2 → Education (highest engagement)  
- User3 → Entertainment (highest engagement)

✅ **Exploration-Exploitation Trade-off**: Critical for success:
- Too little exploration → stuck in suboptimal solutions
- Too much exploration → wasted opportunities
- Optimal balance achieved at ε=0.1 and C=2.0

---

### 2. Classification Model Impact

- **Random Forest (85.5% accuracy)** provided reliable context detection
- Misclassification occasionally led bandit to use sub-optimal policy
- Strong classifier is essential for CMAB performance

---

### 3. Practical Implications

**For Real-World Deployment:**
1. **UCB recommended** for news recommendation systems due to:
   - Superior cumulative performance
   - Theoretical regret guarantees
   - Automatic exploration tuning

2. **User segmentation crucial**: Different user types prefer different content
3. **Cold-start problem**: SoftMax may be better for new users due to broader exploration

---

## 🚀 How to Run

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
pip install rlcmab-sampler
```

### Execution Steps

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/lab3-cmab.git
cd lab3-cmab
```

2. **Ensure datasets are in the correct location:**
```
project/
├── train_users.csv
├── test_users.csv
├── news_articles.csv
└── lab3_results_U20230057.ipynb
```

3. **Run the Jupyter Notebook:**
```bash
jupyter notebook lab3_results_U20230057.ipynb
```

4. **Execute all cells sequentially** to reproduce results

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| Python | ≥3.12 | Runtime environment |
| pandas | Latest | Data manipulation |
| numpy | Latest | Numerical computations |
| matplotlib | Latest | Visualization |
| seaborn | Latest | Statistical plots |
| scikit-learn | Latest | ML models & metrics |
| rlcmab-sampler | Latest | Reward distribution sampler |

---

## 📈 Visualization Summary

The notebook includes the following key visualizations:

1. **Classification Performance:**
   - Confusion matrices for all classifiers
   - Accuracy comparison bar charts

2. **Bandit Algorithm Performance:**
   - Average reward vs time (per context)
   - Hyperparameter sensitivity curves
   - Cumulative reward comparison

3. **Context-Specific Analysis:**
   - Reward distribution per user type
   - Category preference heatmaps

All plots include:
- ✅ Labeled axes
- ✅ Legends
- ✅ Descriptive titles
- ✅ Grid lines for readability

---

## 🎓 Conclusions

This project successfully implemented a CMAB-based news recommendation system with the following achievements:

1. **Robust User Classification:** 85.5% accuracy in context detection
2. **Effective RL Strategies:** Comprehensive evaluation of three bandit algorithms
3. **Optimal Hyperparameters:** Identified best configurations through systematic tuning
4. **End-to-End Pipeline:** Fully functional recommendation engine

**Best Configuration:**
- Classifier: Random Forest
- Bandit Algorithm: UCB with C = 2.0
- Expected Performance: 0.7235 average reward

The system demonstrates that contextual information significantly improves recommendation quality, and UCB provides the most sample-efficient learning in this environment.

---

## 📝 Notes

- All implementations follow the assignment specifications strictly
- The `rlcmab-sampler` package was used as-is without modification
- Random seed set to 42 for reproducibility
- Code is modular and well-documented for easy maintenance

---

**Submission Branch:** firstname_U20230057  
**Repository:** [GitHub Link]  
**Last Updated:** February 13, 2026