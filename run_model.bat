@echo off
REM Run the ML training pipeline using the native Windows virtual environment
call .\.venv\Scripts\activate.bat
python model.py
