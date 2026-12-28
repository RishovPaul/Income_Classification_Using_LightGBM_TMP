# Income_Classification_Using_LightGBM_TMP
Income classification with LightGBM on the U.S. Census Adult dataset (32,561 records), predicting whether annual income exceeds $50,000. Covers EDA, preprocessing, random and grid search tuning, SHAP explainability and a model demonstration. The final model reaches 87.6% test accuracy and 0.93 ROC-AUC. Built with Python and scikit-learn.
# Income Classification Using LightGBM

A supervised binary classification project that predicts whether a person's annual income exceeds $50,000, using census-based demographic, educational and employment information.

## Table of Contents

1. [Problem Definition](#problem-definition)
2. [Dataset](#dataset)
3. [Tech Stack](#tech-stack)
4. [Project Workflow](#project-workflow)
5. [Exploratory Data Analysis](#exploratory-data-analysis)
6. [Data Preprocessing](#data-preprocessing)
7. [Model Building and Tuning](#model-building-and-tuning)
8. [Results](#results)
9. [Model Explainability](#model-explainability)
10. [Model Demonstration](#model-demonstration)
11. [Key Insights and Outcome](#key-insights-and-outcome)
12. [Limitations and Next Steps](#limitations-and-next-steps)

## Problem Definition

The task is to classify individuals into one of two income groups:

| Class | Meaning |
| --- | --- |
| 0 | Annual income of $50,000 or less (<=50K) |
| 1 | Annual income above $50,000 (>50K) |

Predicting income levels helps organizations and government bodies analyze the socio-economic drivers of wealth, evaluate wage disparities across demographic groups and allocate resources.

## Dataset

The project uses the U.S. Census Bureau "Adult" dataset (`data.csv`), with 32,561 records, 13 input features and the target column `Income`.

| Type | Features |
| --- | --- |
| Numerical | Age, fnlwgt, Education-Num, Capital Gain, Capital Loss, Hours per week |
| Categorical | Workclass, Education, Marital Status, Occupation, Relationship, Sex, Country |

About 24% of people in the test set earn more than $50,000, so the classes are imbalanced.

Missing values:

| Feature | Missing |
| --- | --- |
| Workclass | 5.64% |
| Occupation | 5.66% |
| Country | 1.79% |

## Tech Stack

- Language: Python
- Data analysis: pandas, NumPy, SciPy
- Visualization: Matplotlib, Seaborn
- Modeling: LightGBM (`LGBMClassifier`)
- Preprocessing, tuning and evaluation: scikit-learn
- Explainability: SHAP
- Environment: Google Colab

## Project Workflow

1. Import libraries and load the dataset.
2. Identify and handle missing values.
3. Perform exploratory data analysis.
4. Preprocess the data and engineer features.
5. Build a baseline LightGBM model.
6. Tune hyperparameters with Randomized Search.
7. Tune hyperparameters with Grid Search.
8. Evaluate the final model and explain its predictions.
9. Demonstrate the model on new and test-set individuals.

## Exploratory Data Analysis

Histograms, box plots, ECDF plots and count plots show the following:

| Feature | Observation |
| --- | --- |
| Age | Right-skewed; mean about 38, median 37 |
| Hours per week | Sharp peak at 40; nearly half of the people work exactly 40 hours |
| Education-Num | Concentrated at 9 (HS-grad), 10 (some college) and 13 (Bachelors) |
| Capital Gain | About 92% are zero; a spike at 99,999 is almost certainly a capped value |
| Capital Loss | About 95% are zero |
| fnlwgt | A survey sampling weight, right-skewed, of limited analytical value |
| Workclass | Dominated by the private sector |
| Marital Status | Mostly married (civilian spouse) or never married |
| Sex | Males are more than double the number of females |
| Country | Dominated by the United States |

## Data Preprocessing

1. Missing values are filled with "Unknown".
2. The target is encoded as 0 (<=50K) and 1 (>50K).
3. The data is split 80:20 into training (26,048 rows) and test (6,513 rows) sets, stratified on the target with `random_state=42`.
4. Categorical features are one-hot encoded. The encoder is fitted on the training data only, to prevent data leakage.
5. Categories appearing in less than 3% of the training data are grouped together, and the first dummy column of each feature is dropped.
6. Numerical and encoded features are combined, giving 42 features.

## Model Building and Tuning

| Stage | Details |
| --- | --- |
| Baseline | LightGBM with default parameters; 5-fold cross-validation ROC-AUC of 0.9260 |
| Randomized Search | 20 parameter combinations, 5-fold cross-validation |
| Grid Search | 324 parameter combinations, 5-fold cross-validation |

The parameters searched are `num_leaves`, `min_child_samples`, `max_depth`, `subsample` and `colsample_bytree`, with ROC-AUC as the score.

Final model parameters:

| Parameter | Value |
| --- | --- |
| `num_leaves` | 30 |
| `max_depth` | 12 |
| `min_child_samples` | 100 |
| `subsample` | 0.6 |
| `colsample_bytree` | 0.6 |

## Results

### Model comparison on the test set

| Model | Accuracy | Precision (>50K) | Recall (>50K) | F1 (>50K) | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0.8753 | 0.7829 | 0.6671 | 0.7204 | 0.9303 |
| Randomized Search | 0.8773 | 0.7884 | 0.6703 | 0.7246 | 0.9306 |
| Grid Search (final) | 0.8764 | 0.7892 | 0.6639 | 0.7212 | 0.9312 |

The three models are almost identical. The Grid Search model is chosen as the final model on the basis of cross-validated AUC.

### Final model by class

| Class | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| <=50K | 0.90 | 0.94 | 0.92 | 4,945 |
| >50K | 0.79 | 0.66 | 0.72 | 1,568 |

### Confusion matrix

| | Predicted <=50K | Predicted >50K |
| --- | --- | --- |
| Actual <=50K | 4,667 | 278 |
| Actual >50K | 527 | 1,041 |

ROC-AUC is computed from predicted probabilities. An AUC computed from hard 0/1 predictions (0.8038) understates the model's ranking ability.

## Model Explainability

SHAP (SHapley Additive exPlanations) is used to measure how each feature contributes to predictions, using the first 1,000 test rows.

| Feature | Effect |
| --- | --- |
| Marital Status (Married-civ-spouse) | Most influential; being married raises the predicted income |
| Age | Higher age raises the prediction |
| Capital Gain | High gains have a very large positive effect |
| Education-Num | Higher education raises the prediction |
| Hours per week | Longer hours raise the prediction |
| Sex_Male | Being male gives a small positive push, which is a fairness concern |

`fnlwgt` ranks second by split count (14.48%) but is not among the top nine features by SHAP impact. Its high split count comes from its many unique values, so SHAP is the more reliable ranking.

## Model Demonstration

### New individuals

| Person | Prediction | Probability of >50K |
| --- | --- | --- |
| Young sales worker | <=50K | 0.0005 |
| Divorced cleaner | <=50K | 0.0155 |
| Married government professional | >50K | 0.7414 |
| Married executive | >50K | 0.8904 |
| Self-employed doctorate holder | >50K | 0.9984 |

### Test-set checks

- All 10 randomly selected test individuals were predicted correctly. This small sample is partly luck.
- Across 20 random samples of 100 people, mean accuracy is 0.8830 (standard deviation 0.0218, range 0.85 to 0.92).

## Key Insights and Outcome

Outcome: a LightGBM classifier with 87.64% test accuracy and 0.9312 ROC-AUC, compared with 75.93% accuracy from always predicting <=50K.

Insights:

- The main drivers of income are marital status, age, capital gain, education and hours per week.
- Tuning improved accuracy, F1 and AUC by less than 0.002, so the baseline was already close to its limit on these features.
- Test AUC is consistent with cross-validated AUC, with no sign of overfitting.
- The model is stronger on the <=50K class than on the >50K class.

## Limitations and Next Steps

Limitations:

- The model misses about one third of people earning more than $50,000.
- The notebook attributes this to class imbalance and the default 0.5 threshold.
- The model uses sex as a predictor, which is a concern for real decisions.

Next steps:

- Lower the decision threshold or use `class_weight='balanced'` to raise >50K recall.
- Drop `fnlwgt`.
- Audit the use of `Sex_Male`.
