# CalCheck
I320D Project
CalCheck: Estimating Nutrition from a Photo of a Meal

Final project for I 320D: Applied Machine Learning (Fall 2026)

Group: Unsupervised Learners

Members: Ananya Arun, Dylan Dunaway, Krish Kakkar, Tam Nguyen

Description

Maintaining a balanced diet often requires people to monitor their daily nutritional intake. Many traditional nutrition-tracking apps rely on users to manually weigh their food, estimate portion sizes, or search through large food databases. These steps are time-consuming and prone to error.

To address this, we developed CalCheck, a machine learning model that estimates the total calories (kcal), protein (g), carbohydrates (g), and fat (g) of a meal from a single overhead photo. We use Google's Nutrition5k dataset, which pairs food images with nutritional information for 5,006 unique dishes. Our approach combines image preprocessing, target standardization, and transfer learning with three pretrained CNN architectures (MobileNetV2, ResNet50, and VGG16), each adapted for multi-output regression and compared against a baseline using regression metrics. We also test whether fine-tuning improves the best model, and package the final model in a small Streamlit demo app.

Our goal was to explore how effective machine learning can be for automated, image-based nutrition estimation as a more convenient alternative to manual tracking.

The estimates are approximate. A single photo cannot show portion weight, hidden ingredients, or cooking method, so the output should not be treated as verified nutrition facts.

Data

We use Google's Nutrition5k dataset (5,006 dishes). We use the dishes that have an overhead photo in the official train/test lists, which gives 3,262 dishes split into 2,204 train / 551 validation / 507 test. Each dish has four labels: calories (kcal), protein (g), carbohydrates (g), and fat (g). Photos are resized with padding to 224×224, and labels are standardized using training dishes only.

The photos are not stored here. Notebook 1 downloads them from the public Nutrition5k bucket.

Thames, Q., et al. Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food. CVPR 2021.

Approach
Data preparation. Merge the two café metadata files, keep one row per photo, attach the official train/test split, and add a validation split. Labels are standardized using training-set means and standard deviations only.
Baselines and backbone comparison. Compare a "predict the training mean" baseline against frozen MobileNetV2, ResNet50, and VGG16 backbones. Each model uses global average pooling and a small dense head that predicts the four standardized values, trained with a custom weighted MAE loss. MobileNetV2 was selected on validation performance.
Fine-tuning. Unfreeze the last 30 layers of the MobileNetV2 backbone (keeping BatchNorm frozen) and continue training at a low learning rate (Adam, 1e-5) with early stopping.
Evaluation. Compare the frozen and fine-tuned models on the validation set, choose one, then score the test set once. Includes error analysis of the largest misses.

Images are resized with padding to 224×224. The saved model already includes MobileNetV2 preprocessing, so raw 0–255 pixel values go in.

Results

Final model: frozen MobileNetV2, evaluated once on the 507 held-out test dishes.

Target	Baseline MAE (training mean)	CalCheck MAE	CalCheck R²
Calories (kcal)	168.7	82.4	0.712
Protein (g)	15.2	7.9	0.625
Carbohydrates (g)	13.8	8.3	0.547
Fat (g)	10.7	6.0	0.610

Frozen vs. fine-tuned (validation MAE): the frozen model was better for calories (70.0 vs. 72.0 kcal) and carbohydrates (6.29 vs. 6.73 g), tied on protein (6.83 g for both), and very slightly worse on fat (5.21 vs. 5.17 g). We kept the frozen model.

Error analysis: the model tends to underestimate high-calorie and multi-ingredient dishes. Dishes above the training median (208.2 kcal) had an average error of 94.8 kcal, compared with 45.7 kcal for dishes below it.

![Test MAE](CalCheck_Slide9_Test_MAE.png)

Demo

Live app: (https://calcheck-i320d-hic7kuvzsqeyshu5vakxsn.streamlit.app/)

Upload an overhead photo of a meal to get estimated calories, protein, carbs, and fat.

Files

- `CalCheck I320D Final Project_.ipynb` (notebook 1) — builds the dataset, trains the baseline and three frozen backbones, saves the best model
- `Krish_modle fine_tuning.ipynb` (notebook 2) — fine-tunes MobileNetV2 and saves the result
- tam_evaluation_metric.ipynb (notebook 3) — validation comparison, error analysis, final test scores
- calcheck_dishes_with_validation.csv — dish labels and train/validation/test split
- calcheck_MobileNetV2_frozen.keras (final model) and calcheck_MobileNetV2_finetuned.keras — saved models
- dish_metadata_cafe1.csv, dish_metadata_cafe2.csv, rgb_train_ids.txt, rgb_test_ids.txt — original Nutrition5k files
- FINAL_test_metrics.csv, FINAL_test_predictions.csv, krish_finetune_history.csv, CalCheck_Slide9_Test_MAE.png — results
- app.py, requirements.txt — Streamlit app


How to Run

The notebooks have saved outputs, so you can read them directly on GitHub. To re-run them in Google Colab:

In Google Drive, create a folder MyDrive/Nutrition5k and put the .csv, .txt, and .keras files from this repo directly inside it.
Open the notebooks in Colab with a GPU runtime and run them in the order listed above: notebooks 1, 2, then 3. Notebook 1 downloads the photos first.

To run the app locally instead (Python 3.11), download this repo and run pip install -r requirements.txt, then python -m streamlit run app.py.

Limitations
One photo cannot show portion weight, hidden ingredients, or cooking method.
The model was trained on overhead cafeteria-style photos and may not generalize to other angles or foods.
Errors are largest for high-calorie, multi-ingredient dishes.
Outputs are estimates for a class project, not dietary or medical advice.
