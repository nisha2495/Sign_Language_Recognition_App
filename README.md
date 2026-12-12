# Sign_Language_Recognition_App
Sign Language Recognition App using Python, MediaPipe and Machine Learning. Detects Hello and ThankYou signs live from camera.
# Sign Language Recognition App 🤟

This app helps people with hearing disabilities to communicate with others using Sign Language.

It uses your Camera to detect your hand and predicts the Sign in real-time.

## Demo
- Show `Hello` sign -> App shows `Sign: Hello`
- Show `ThankYou` sign -> App shows `Sign: ThankYou`
- Press `A` to add word to Sentence

## How It Works
1. MediaPipe Hand Landmarker detects 21 points of your hand
2. RandomForest Classifier predicts which Sign it is
3. Live prediction shows on Camera

## Signs Trained
- Hello
- ThankYou

## How to Run

```bash
pip install -r requirements.txt
python collect.py  # To collect new sign data - Auto Save 100 images
python app.py      # To run live app
