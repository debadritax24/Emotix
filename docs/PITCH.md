# Demo Overview & Script

## 1. Elevator Pitch (30 Seconds)

> "**Emotix** is a real-time computer-vision console powered by a custom Convolutional Neural Network trained on FER-2013. From a browser camera or uploaded image, it detects faces, classifies 7 visible facial expressions (`Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`, `Surprise`), tracks real per-session expression telemetry, and offers optional expression-matched music suggestions—with privacy-first transient image processing."

## 2. Key Talking Points

1. **CNN Vision Pipeline**: 4-block TensorFlow/Keras CNN (`48×48` grayscale ROI) with multi-pass OpenCV Haar Cascade + CLAHE face detection (`67.85%` held-out FER-2013 test accuracy).
2. **Responsible Presentation**: Explicitly frames predictions as **visible facial-expression classifications** only—never claiming to read a person's actual emotional or psychological condition.
3. **Privacy-First & Production Hardened**: Consent-gated webcam capture, zero persistence of raw camera frames, Redis-backed rate limiting (`60/min`), strict SHA-256 model artifact verification, and Docker + Render deployment readiness.
4. **Optional Expression-Adaptive Media**: Maps detected visible expressions to music genres and BPM tracks (`src/emotix/actions.py`).

## 3. 2-Minute Live Demo Flow

1. Open the EMOTIX Workbench ([https://emotix-tm0f.onrender.com/](https://emotix-tm0f.onrender.com/) or local `/`).
2. Start **Image Analysis** to drag and drop (or paste) a portrait and inspect the Haar face ROI box, runner-up margin, latency, and ranked 7-class probabilities.
3. Switch to **Live Detection** (accepting the camera consent prompt) to show real-time Haar face bounding boxes, Pause/Resume/Stop controls, and live confidence scores.
4. Open **Analytics** to show real, non-fabricated session distribution charts, confidence progression, and recent analysis logs.
5. Click **Reset Session** and confirm to demonstrate instant per-session state reset.
