# app.py

import torch
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import pipeline
import gradio as gr
import time

# Load the fine-tuned model and tokenizer
print("Loading fine-tuned model...")
model_path = "./models/final_bert_news_classifier"
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)

# Create a classification pipeline
classifier = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    device=0 if torch.cuda.is_available() else -1
)

# Define the prediction function
def predict_news_topic(headline):
    start_time = time.time()
    
    # Run prediction
    result = classifier(headline)[0]
    
    # Format results
    label_map = {
        "LABEL_0": "World News",
        "LABEL_1": "Sports",
        "LABEL_2": "Business",
        "LABEL_3": "Science/Tech"
    }
    
    topic = label_map[result['label']]
    confidence = round(result['score'] * 100, 2)
    processing_time = round(time.time() - start_time, 4)
    
    return f"Topic: {topic}\nConfidence: {confidence}%\nProcessing time: {processing_time}s"

# Create Gradio interface
demo = gr.Interface(
    fn=predict_news_topic,
    inputs=gr.Textbox(
        lines=2, 
        placeholder="Enter news headline here...",
        label="News Headline"
    ),
    outputs=gr.Textbox(
        label="Classification Result"
    ),
    title="News Topic Classifier",
    description="This AI tool classifies news headlines into one of four categories using a fine-tuned BERT model.",
    examples=[
        ["Stock markets reach all-time high amid economic recovery"],
        ["New scientific discovery could revolutionize energy production"],
        ["National team wins championship in dramatic final match"],
        ["International summit addresses global climate concerns"]
    ],
    theme="default"
)

# Launch the application
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)