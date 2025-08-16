Cuisine Classification with Decision Trees

This project applies Machine Learning (Decision Trees) to predict the cuisine type of recipes (Chinese, Indian, Japanese, Korean, Thai) based on their ingredients.

📌 Project Overview

Goal: Build a classifier that predicts the cuisine type given a recipe’s ingredients.

Dataset: Recipes with ingredient presence (binary features) and cuisine labels.

Approach:

Preprocess dataset by selecting Asian & Indian cuisines.

Split data into training and test sets (30 random samples per cuisine for testing).

Train a Decision Tree Classifier with max depth tuning.

Evaluate performance using a confusion matrix.

⚙️ Workflow

Data Selection

asian_indian_recipes = recipes[recipes.cuisine.isin(["korean", "japanese", "chinese", "thai", "indian"])]
cuisines = asian_indian_recipes["cuisine"]
ingredients = asian_indian_recipes.iloc[:,1:]


Train-Test Split

Randomly sampled 30 recipes per cuisine for testing.

Remaining recipes used for training.

bamboo_test = bamboo.groupby("cuisine", group_keys=False).apply(lambda x: x.sample(sample_n))
bamboo_train = bamboo[~bamboo.index.isin(bamboo_test.index)]


Model Training

Initial tree with max_depth=3 for visualization.

Final model with max_depth=15 for better accuracy.

from sklearn import tree
bamboo_train_tree = tree.DecisionTreeClassifier(max_depth=15)
bamboo_train_tree.fit(bamboo_train_ingredients, bamboo_train_cuisines)


Prediction & Evaluation

Predictions made on test set.

Performance measured using a confusion matrix (normalized to %).

from sklearn.metrics import confusion_matrix
bamboo_confusion_matrix = confusion_matrix(bamboo_test_cuisines, bamboo_pred_cuisines, labels=test_cuisines)

📊 Results

Confusion Matrix (% of predictions per true class):

Chinese: 60% correctly classified, 36.67% misclassified as Korean.

Indian: 76.67% correctly classified, small errors to Korean/Thai.

Japanese: 36.67% correctly classified, often confused with Korean (36.67%).

Korean: Best performance with 90% accuracy.

Thai: 40% correctly classified, errors mainly to Korean (26.67%) and Indian (20%).

👉 The model performs well overall but struggles with distinguishing Japanese vs. Korean and Thai vs. Indian recipes due to overlapping ingredients.

📈 Key Learnings

Decision Trees can capture important ingredient patterns for cuisine classification.

Model depth tuning is crucial — shallow trees underfit, while deeper trees improve classification.

Confusion matrix visualization helps identify which cuisines are often confused.

🚀 Future Improvements

Use Random Forests or Gradient Boosting for better accuracy.

Apply TF-IDF / NLP features on full recipe text instead of binary ingredients.

Perform hyperparameter tuning with cross-validation.

🛠️ Tech Stack

Python

Pandas, NumPy for data handling

Scikit-learn for modeling

Matplotlib for visualization
