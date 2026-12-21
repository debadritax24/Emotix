# Contributing to Emotix

Thanks for contributing to **Emotix**!

## Development Workflow

1. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the unit test suite before and after your changes:
   ```bash
   PYTHONPATH=src python -m unittest discover -s tests -v
   ```
3. Keep `tensorflow` and `cv2` imports lazy inside functions/methods so core modules remain importable in lightweight environments.
4. Update `MEMORY.md` whenever you change model hyperparameters, emotion labels, or API contracts.
