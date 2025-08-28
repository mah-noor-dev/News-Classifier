 News Topic Classifier Using BERT

## Overview
This project fine-tunes a BERT model to classify news headlines into four categories: World News, Sports, Business, and Science/Tech. The model is trained on the AG News dataset and deployed as a web application using Gradio.

## Project Structure
Task1-News-Classifier/
├── news_classifier.ipynb # Jupyter notebook for training and evaluation
├── app.py # Gradio application for deployment
├── requirements.txt # Python dependencies
├── models/ # Directory for saved models
└── README.md # Project documentation
## Installation
1. Clone this repository
2. Install dependencies: `pip install -r requirements.txt`
3. Run the Jupyter notebook to train the model: `jupyter notebook news_classifier.ipynb`
4. Launch the web app: `python app.py`

## Usage
After launching the web app, open your browser and navigate to `http://localhost:7860`. Enter a news headline in the text box, and the model will predict its topic category with a confidence score.

## Model Performance
The fine-tuned BERT model achieves:
- Accuracy: ~94%
- F1-score: ~94%

## Key Features
- Fine-tuned BERT-base-uncased model
- Interactive web interface
- Real-time predictions
- Confidence scoring
- Example headlines for testing

## Technologies Used
- Hugging Face Transformers
- PyTorch
- Gradio for deployment
- AG News Dataset