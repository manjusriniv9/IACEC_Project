# Can Examples That Are Learned Late During Neural-Network Training Be Identified and Filtered to Improve Classification Performance on Datasets Containing Noisy Labels?

## 1. Objective

The main goal of our IACEC project is to develop and evaluate a machine-learning approach that improves classification performance when training datasets contain incorrect labels.

The project proposes **Late-Learner Filtering (LLF)**, a method based on the idea that neural networks tend to learn correctly labeled examples earlier than incorrectly labeled ones.

By identifying examples that are learned late, the method aims to detect potentially incorrect labels, remove them from training, and improve model performance.

### Research Questions

The project aims to answer the following questions:

1. Does LLF outperform a standard Multilayer Perceptron (MLP) when training labels contain noise?
2. Is targeted filtering more effective than randomly removing training examples?
3. Does LLF improve macro-F1 and balanced accuracy compared with early stopping and class weighting?
4. How does the effectiveness of LLF change with noise level, class imbalance, and dataset characteristics?
5. Is removing suspicious examples more effective than correcting their labels?

---

## 2. Background and Motivation

Supervised machine-learning algorithms rely on labeled training datasets. However, real-world datasets are not always perfectly labeled.

Incorrect labels can occur for several reasons:

- Human annotation mistakes.
- Ambiguous observations.
- Inconsistent labeling criteria.
- Systematic confusion between similar classes.
- Errors introduced during data collection or preprocessing.

These errors are commonly referred to as **label noise**.

Label noise can negatively affect classification performance because the model attempts to learn patterns associated with incorrect labels.

Neural networks are particularly interesting in this context because they can eventually memorize incorrectly labeled training examples.

### 2.1 Learning Dynamics

During neural-network training, examples are not necessarily learned at the same speed.

Examples containing clear and consistent patterns may be learned during the first epochs.

Other examples may require more training before the model predicts their labels correctly.

Incorrectly labeled examples can remain difficult for longer because their labels contradict patterns learned from other observations.

This motivates the hypothesis behind LLF:

> Examples that remain difficult during the early stages of training are more likely to contain incorrect labels.

However, this assumption has limitations.

A correctly labeled example may also be difficult because it belongs to a minority class, lies close to a decision boundary, or contains ambiguous features.

Therefore, high training loss alone is not sufficient evidence that a label is incorrect.

LLF combines learning dynamics with additional filtering criteria to reduce the risk of removing valid training examples.

---

## 3. Datasets

### 3.1 OpenML-CC18 Benchmark

The experiments use the **OpenML-CC18 Curated Classification Benchmark**, available through OpenML study 99.

The benchmark contains 72 classification datasets covering different characteristics, including:

- Dataset size.
- Number of attributes.
- Number of classes.
- Class distribution.
- Classification difficulty.

The benchmark is available at:

https://www.openml.org/s/99

The objective is to evaluate LLF across datasets with different characteristics rather than relying on a single classification problem.

### 3.2 Dataset Selection

Two execution modes are supported.

**Quick mode**

- Uses the eight smallest datasets.
- Uses stratified three-fold cross-validation.
- Intended for testing the implementation and obtaining preliminary results.

**Full mode**

- Uses the complete OpenML-CC18 collection.
- Uses the original OpenML evaluation splits when applicable.
- Uses stratified five-fold cross-validation for subsampled datasets.

To reduce computational requirements, datasets containing more than 5,000 observations are stratified-subsampled to 5,000 rows.

This preserves the approximate class distribution while limiting training time.

However, subsampling also means that the original OpenML splits cannot be used for those datasets.

### 3.3 Dataset Characteristics

For each dataset, the following information is recorded:

| Characteristic | Description |
|---|---|
| Dataset | Dataset name |
| Rows | Number of observations |
| Attributes | Number of input features |
| Classes | Number of target classes |
| Minority class | Proportion of observations belonging to the smallest class |

These characteristics are later used to investigate whether LLF performs differently depending on dataset difficulty and class imbalance.

---

## 4. Data Preprocessing

Preprocessing is performed separately for each training fold.

This is important because preprocessing the complete dataset before splitting would introduce information from the test data into the training process.

### 4.1 Numerical Features

Numerical attributes are processed using:

1. Median imputation for missing values.
2. Standardization using `StandardScaler`.

Standardization transforms the features to have approximately zero mean and unit variance.

This helps the neural network train more consistently when numerical attributes have different scales.

### 4.2 Categorical Features

Categorical attributes are processed using:

1. Missing-value imputation with a dedicated category.
2. One-hot encoding.

Unknown categories encountered during testing are ignored.

### 4.3 Preventing Data Leakage

The preprocessing pipeline is fitted only on the training fold.

The same fitted transformation is then applied to the test fold.

This ensures that test data does not influence:

- Missing-value statistics.
- Feature scaling.
- Categorical encoding.

---

## 5. Label Noise Generation

To evaluate whether LLF can detect incorrect labels, artificial label noise is introduced into the training data.

Because the original labels are known, it is possible to measure how many artificially corrupted labels are correctly identified.

Importantly, **noise is introduced only into training labels**.

Test labels remain unchanged.

Two types of label noise are considered.

### 5.1 Symmetric Label Noise

Under symmetric noise, a training label is randomly replaced by another class.

The replacement class is always different from the original label.

For a classification problem with K classes, a selected label is replaced by one of the other K-1 classes.

The following noise rates are evaluated:

| Noise Rate | Description |
|---|---|
| 0% | No artificial label noise |
| 10% | Approximately 10% of training labels are changed |
| 20% | Approximately 20% of training labels are changed |
| 30% | Approximately 30% of training labels are changed |
| 40% | Approximately 40% of training labels are changed |

Symmetric noise represents random labeling mistakes.

### 5.2 Asymmetric Label Noise

Asymmetric noise represents systematic labeling errors.

Instead of randomly selecting another class, labels are changed according to a consistent mapping.

For multiclass datasets, class c is changed to class c+1, with the final class mapped back to the first.

For binary classification, only class 0 is changed to class 1.

This distinction is important because asymmetric noise can modify the class distribution.

The following nominal noise rates are evaluated:

- 20%.
- 40%.

For binary datasets, the actual percentage of all training examples flipped can be lower than the nominal rate because only class 0 is eligible.

### 5.3 Recording Corrupted Labels

During noise generation, the implementation records a Boolean mask indicating which labels were changed.

This allows the experiment to distinguish between:

- Correctly identified noisy examples.
- Correctly labeled examples incorrectly flagged as suspicious.
- Noisy examples that were not detected.

This information is used to calculate detection precision and recall.

---

## 6. Baseline Neural Network

All experiments use the same basic Multilayer Perceptron architecture.

Using the same architecture ensures that performance differences are primarily associated with the training strategy rather than differences in model complexity.

### 6.1 Architecture

| Parameter | Value |
|---|---|
| Model | Multilayer Perceptron |
| Hidden layers | 1 |
| Hidden units | 64 |
| Activation function | ReLU |
| Dropout | 0.2 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 128 |
| Training epochs | 50 |
| Loss function | Cross-entropy |

### 6.2 Standard Training

The standard MLP is trained for 50 epochs using all available training examples, including potentially incorrect labels.

This model serves as the main baseline.

Its performance is compared with the proposed LLF method.

### 6.3 Early Stopping

An additional baseline uses early stopping.

Ten percent of the training fold is reserved for validation.

Training stops after six consecutive epochs without sufficient improvement in validation loss.

The model weights from the best validation epoch are restored.

The purpose of this baseline is to investigate whether limiting training duration can reduce memorization of incorrect labels.

### 6.4 Class-Weighted Training

Another baseline uses class weights.

The contribution of each class to the training loss is weighted inversely to its frequency.

This gives greater importance to minority classes.

Class weighting addresses class imbalance, but it does not explicitly identify incorrectly labeled examples.

---

## 7. Proposed Method: Late-Learner Filtering

Late-Learner Filtering is designed to identify training examples whose labels are potentially incorrect.

The method consists of four main stages:

1. Warm-up training.
2. Identification of suspicious examples.
3. Class protection.
4. Retraining using filtered data.

### 7.1 Warm-Up Training

First, the MLP is trained for a limited number of epochs.

During this phase, the training loss of every individual example is recorded after each epoch.

The purpose is to observe how quickly the model learns each training example.

Examples that become easy early in training generally produce lower losses.

Examples that remain difficult retain higher losses.

The warm-up length can be selected automatically using validation loss.

The maximum warm-up duration is 40 epochs, with a target minimum of five epochs.

### 7.2 Learning-Dynamics Score

For each training example, the average loss across the warm-up period is calculated.

The logarithm of this average is used as the example's score.

The score is defined as:

\[
s_i = \log\left(
\frac{1}{T}
\sum_{t=1}^{T} L_{i,t}
+ 10^{-6}
\right)
\]

Where:

- \(s_i\) is the score of training example i.
- \(T\) is the selected number of warm-up epochs.
- \(L_{i,t}\) is the loss of example i at epoch t.

A higher score indicates that an example remained difficult during the warm-up period.

### 7.3 Gaussian Mixture Model

The scores are analyzed separately for each class.

A two-component Gaussian Mixture Model (GMM) is fitted to the scores belonging to each class.

The two components represent:

- A lower-loss group.
- A higher-loss group.

The component with the higher mean is considered the suspicious group.

An example is flagged when:

1. Its probability of belonging to the higher-loss component exceeds 0.5.
2. The warm-up model predicts a different class from its observed training label.

Combining these conditions reduces reliance on training loss alone.

### 7.4 Class Protection

A limitation of loss-based filtering is that minority classes or difficult classes may also be learned slowly.

Removing these examples could damage classification performance.

To reduce this risk, LLF introduces class protection.

A class is skipped during filtering when:

- It contains fewer than 10 training examples.
- The warm-up model correctly predicts fewer than half of the examples belonging to that class.

The objective is to avoid removing examples from classes that the model has not learned sufficiently.

### 7.5 Retraining

After suspicious examples have been identified, they are removed from the training dataset.

A new MLP is then trained using the remaining examples.

The final model is evaluated using the original, unchanged test labels.

This allows the experiment to determine whether removing suspicious training examples improves classification performance.

---

## 8. Experimental Setup

### 8.1 Compared Methods

Six model variants are evaluated.

| Model | Description |
|---|---|
| `mlp` | Standard MLP |
| `mlp_early_stop` | MLP with early stopping |
| `mlp_random_removal` | MLP trained after random example removal |
| `mlp_class_weights` | MLP trained with class weights |
| `ours` | Late-Learner Filtering |
| `ours_class_weights` | Late-Learner Filtering combined with class weights |

### 8.2 Random Removal Baseline

The random-removal baseline removes the same number of examples per class as LLF.

However, the examples are selected randomly.

This comparison is particularly important.

If LLF performs better than random removal, it suggests that the selection of suspicious examples provides additional value beyond simply reducing the training dataset.

### 8.3 LLF Combined With Class Weights

LLF and class weighting address different problems.

LLF attempts to identify and remove incorrect labels.

Class weighting attempts to reduce the influence of class imbalance.

The combined method investigates whether both techniques can be used together.

### 8.4 Cross-Validation

The models are evaluated using identical training and test folds.

For each fold:

1. Preprocessing is fitted using training data.
2. Artificial label noise is introduced into training labels.
3. All model variants are trained using the same noisy labels.
4. Predictions are generated for the clean test fold.
5. Evaluation metrics are recorded.

This procedure is repeated for the selected datasets and noise levels.

---

## 9. Evaluation Metrics

Three classification metrics are used.

### 9.1 Accuracy

Accuracy measures the proportion of correctly classified examples.

\[
Accuracy =
\frac{\text{Correct Predictions}}
{\text{Total Predictions}}
\]

Accuracy is easy to interpret.

However, it may be misleading when the dataset contains strongly imbalanced classes.

A model can obtain high accuracy by predicting the majority class frequently.

### 9.2 Balanced Accuracy

Balanced accuracy calculates the average recall across classes.

\[
BalancedAccuracy =
\frac{1}{K}
\sum_{c=1}^{K} Recall_c
\]

This gives equal importance to every class.

Balanced accuracy is particularly useful when evaluating imbalanced datasets.

### 9.3 Macro-F1

Macro-F1 is the main evaluation metric.

It calculates the F1 score independently for each class and then averages the results.

\[
MacroF1 =
\frac{1}{K}
\sum_{c=1}^{K} F1_c
\]

The F1 score combines precision and recall.

Macro-F1 is useful because it considers classification quality across all classes without weighting larger classes more heavily.

### 9.4 Noise Detection Precision

Detection precision measures the proportion of flagged examples that were actually mislabeled.

\[
Precision =
\frac{\text{Correctly Flagged Noisy Examples}}
{\text{All Flagged Examples}}
\]

High precision means that relatively few correctly labeled examples are removed.

### 9.5 Noise Detection Recall

Detection recall measures the proportion of artificially corrupted labels successfully identified.

\[
Recall =
\frac{\text{Correctly Flagged Noisy Examples}}
{\text{All Noisy Examples}}
\]

High recall means that the method identifies a large proportion of corrupted labels.

### 9.6 Statistical Significance

The Wilcoxon signed-rank test is used to compare paired model results.

The comparisons are performed at the same dataset, fold, and noise level.

The main hypothesis is that LLF achieves better performance than the baseline method.

The analysis reports:

- Mean performance difference.
- Number of comparisons where LLF wins.
- Number of comparisons where LLF loses.
- One-sided Wilcoxon p-value.

When at least 10 datasets are available, the test uses dataset-level averages as paired observations.

Otherwise, dataset/fold observations are used.

The tests are not corrected for multiple comparisons and should therefore be interpreted as exploratory.

---

## 10. Experimental Results

### 10.1 Learning Dynamics of Clean and Noisy Labels

