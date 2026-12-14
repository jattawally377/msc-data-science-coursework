# MSc data science coursework

Coursework from the MSc in Artificial Intelligence and Data Analytics at Northeastern University London, 2026, plus one personal project. Each folder holds one project. Datasets are not included; each section says where the data came from.

## credit-risk: deep learning against traditional machine learning

Module LDSCI7227 (Machine Learning), assessment 2. `credit_risk_german_credit.ipynb`; written report `credit_risk_report.pdf`.

- **Question:** which model best separates good and bad credit risks when a missed defaulter costs more than a false alarm?
- **Data:** Statlog German Credit Data, UCI Machine Learning Repository (CC BY 4.0), read from the UCI address in the notebook. 1,000 applicants, 700 good and 300 bad (notebook text, cell on data inspection).
- **Methods:** exploratory analysis with chi squared tests; a Keras multilayer perceptron (MLP) with a grid of 216 settings (output table "216 rows x 9 columns"); random forest and XGBoost tuned with GridSearchCV; SMOTE (synthetic minority oversampling) on MLP training data only and class weights for the trees; models ranked by business cost.
- **Results (notebook outputs):** XGBoost ROC AUC (area under the receiver operating characteristic curve) 0.8031; total business cost EUR 103,000 for XGBoost, EUR 104,000 for the default MLP and EUR 142,500 for random forest. The cost of a missed defaulter (EUR 5,000) and a false alarm (EUR 500) were set in the assessment brief.

## diabetes-lasso-pca: LASSO, PCA, classification and clustering

Module LDSCI7227, assessment 1. `diabetes_lasso_pca.ipynb`

- **Data:** scikit learn's bundled diabetes dataset (`load_diabetes`), 442 patients, 10 predictors. Licence: [TO CONFIRM].
- **Methods:** LASSO (least absolute shrinkage and selection operator) tuned with GridSearchCV, principal component analysis (PCA), logistic regression, and clustering compared against the classifier.
- **Results (notebook outputs):** test R squared 0.455 (LASSO features) and 0.443 (five PCA components); first component 40.19 percent of variance; logistic regression on PCA components: accuracy 0.76, F1 0.77, recall 0.79; clustering accuracy 0.70.

## ofs-classification: providers below their sector benchmark

Module Theory and Applications of Data Analytics (TADA), assessment 2. `ofs_classification.ipynb`; written report `ofs_classification_report.pdf`.

- **Data:** Office for Students student outcomes data (`officeforstudents.org.uk`), 481 rows and 70 columns before cleaning. Licence: [TO CONFIRM].
- **Methods:** cleaning of suppressed values, then Decision Tree, Logistic Regression, Gaussian Naive Bayes and K Nearest Neighbours (KNN) tuned with GridSearchCV on F1.
- **Results (notebook outputs):** best cross validated F1 of 0.706 (Decision Tree), 0.628 (Logistic Regression), 0.694 (Naive Bayes) and 0.73 (KNN).
- The notebook keeps one error output (cell 25, a column not found), as submitted.

## chess-analysis

`chess_analysis.ipynb`. Module code and dataset source: [TO CONFIRM]. The notebook keeps one error output (cell 85), as submitted.

## power-plant-oop

Module LDSCI7234 (Programming for Data Applications), assessment 1. `power_plant_oop.html` is an HTML export of the notebook, which includes the assessment questions. A `PowerPlant` class hierarchy with child classes for renewable, fossil fuel and nuclear plants. Dataset source: [TO CONFIRM].

## global-education

Module LDSCI7234, assessment 2. `global_education_analysis.html` is an HTML export. Literacy and education indicators compared by continent and income group. Dataset source: [TO CONFIRM].

## gambia-rainfall-lstm (personal project)

`gambia_rainfall_data_pull.ipynb` pulls daily CHIRPS rainfall for The Gambia; `gambia_rainfall_lstm.ipynb` trains a two layer LSTM on 30 day input sequences. Both notebooks were saved without outputs, so no results are reported here [TO CONFIRM: rerun to record results].
