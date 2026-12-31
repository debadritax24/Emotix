# Contributing to Emotix

## Development Workflow

1. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env
   ```
2. Run the full verification checks before and after your changes:
   ```bash
   node --check static/app.js
   python -m compileall -q app.py src scripts tests
   pytest -v
   ```
3. Keep heavy imports (`tensorflow`, `cv2`) lazy inside functions/methods so core modules remain fast to import in lightweight tooling and tests.
4. Keep `MEMORY.md` and `README.md` aligned whenever you change model hyperparameters, emotion labels, or API contracts.
