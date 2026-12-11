# CalCheck — Streamlit demo

A class-project photo upload app using the **saved frozen MobileNetV2** model. Users upload an RGB food image and receive **estimated calories (kcal), protein (g), carbohydrates (g), fat (g)**. The prediction is not a verified nutritional measurement.

## Run on a Mac or Windows computer

1. Unzip the package into a new folder. The files `app.py`, `requirements.txt`, `calcheck_MobileNetV2_frozen.keras`, and `calcheck_dishes_with_validation.csv` must be **in the same folder**.
2. Install Python **3.11** (recommended) if not installed.
3. Open Terminal (macOS) or PowerShell (Windows), navigate to the folder, and create a virtual environment:

   **Mac:**
   ```bash
   cd ~/Desktop/CalCheck_Streamlit_App
   python3.11 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   python -m streamlit run app.py
   ```

   **Windows:**
   ```powershell
   cd "$HOME\Desktop\CalCheck_Streamlit_App"
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   python -m streamlit run app.py
   ```

4. Open http://localhost:8501 if the browser doesn't open automatically.
5. Upload a JPG/PNG meal photo and click **Estimate nutrition**. For best results, try an overhead photograph like the training photos.
6. Press Ctrl+C in Terminal to stop the server.

If `python3.11` is not found, install Python 3.11 first or use `python3` if it points to a compatible version. If you unzipped the folder somewhere else, replace the `cd` path with its actual location.

## Why the CSV is bundled

This specific pretrained model predicts **standardized values**, not direct calories and grams. The app computes means and pandas sample standard deviations using **only the training rows** in the teammate-supplied `calcheck_dishes_with_validation.csv`, then transforms all four outputs back to their original units. No label values are used as model inputs.

## Match the team's image training pipeline

Input is decoded to RGB and transformed with `tf.image.resize_with_pad(...,224,224)`, with raw 0–255 float values. The saved model **already** contains `mobilenet_v2.preprocess_input`, so the app must not apply that transformation again. Saved model is loaded with `compile=False` since the custom training loss is not needed for prediction.

## How to record the demo

- Start screen recording.
- Show the CalCheck page and upload a food photo.
- Click **Estimate nutrition** and explain the four model estimates.
- Point out the limitations disclaimer.

## Limitations

The single-photo approach cannot directly measure dish mass, hidden ingredients, or cooking methods. The model was trained on overhead RGB imagery from Nutrition5k, and may not generalize to arbitrary camera angles. Results are approximate and should not be relied on for dietary or medical decisions.
