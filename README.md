# Real Estate Price Predictor 

A Machine Learning project implementing a Multiple Linear Regression model from scratch using `scikit-learn` to estimate apartment rental prices in Ljubljana based on spatial features.

##  Features
* **Supervised Learning:** Trains a Linear Regression model using multi-dimensional input matrices (Surface in m² and Distance to city center in KM).
* **Feature Coefficient Analysis:** Extracts and interprets model weights to quantify the economic impact of size expansion vs. geographical distance.
* **Model Evaluation:** Implements Mean Absolute Error (MAE) metrics to calculate prediction accuracy boundaries.
* **Visual Evaluation:** Generates a regression scatter plot (`evaluacion_modelo.png`) mapping Actual vs. Predicted values against a perfect prediction baseline.

## Tech Stack
* **Language:** Python 3.12
* **Libraries:** Scikit-Learn (sklearn), Pandas, Matplotlib

## Model Accuracy Evaluation
The chart below displays how closely the trained model's predictions align with the actual data distribution:

![Model Evaluation](evaluacion_modelo.png)

## Project Context
This project highlights the application of linear algebra and calculus principles to practical data science problems, demonstrating structural model training, data shapes manipulation, and predictive feature scoring.