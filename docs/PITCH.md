# Hackathon Pitch & Demo Script

## 1. Elevator Pitch (30 Seconds)

> "Every day, millions of people interact with screens while experiencing hidden stress, sadness, or burnout—yet software remains emotionally blind. **Emotix** uses a Convolutional Neural Network to read facial expressions in real time from a standard camera, turning raw visual signals into empathetic AI actions: adaptive mood-based music and proactive mental-health check-ins when sustained distress is detected."

## 2. Key Talking Points

1. **Problem**: Standard AI interfaces ignore non-verbal emotional cues.
2. **Solution**: Lightweight 4-block CNN trained on 48×48 facial expression data (`Happy`, `Sad`, `Angry`, `Fear`, `Surprise`, `Disgust`, `Neutral`).
3. **Real-World Impact**:
   - **Proactive Wellness**: Sliding-window distress tracker detects prolonged negative affect and surfaces calming breathing prompts + verified crisis helplines.
   - **Mood-Adaptive Media**: Curates music genres and tempos (BPM) tailored to uplift or match the user's current mood.
4. **Engineering Highlights**: Works both as a live OpenCV desktop runner and a Flask web dashboard with graceful fallback mode for instant demos.

## 3. 2-Minute Live Demo Flow

1. Open `http://localhost:5000`.
2. Show the **Live Camera** tab predicting facial expressions in real time with probability bars.
3. Point out the **Mood-Based Music Engine** updating tracks and BPM dynamically.
4. Upload or simulate a sequence of distressed expressions to demonstrate the **Wellness & Distress Monitor** triggering supportive resources.
5. Click **Reset Session** to show clean state management.
