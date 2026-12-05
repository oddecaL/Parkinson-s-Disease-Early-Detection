# Parkinson's speech pipeline

This project builds a subject-level speech classification pipeline for PD detection from MDVR-KCL audio files.

## Run on any machine

1. Install Python 3.10+.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the single entry file:

```bash
python Parkinsons.py
```

## Notes
- The pipeline uses grouped subject splits so the same subject never appears in both train and test.
- H&Y staging is not fabricated; if no reliable per-file label is found, experiments run in binary mode.
- The default run is a lightweight smoke test that still produces figures and logs under outputs/.
- The entry file now checks for the required packages before starting.
