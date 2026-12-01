@echo off
REM Launch Streamlit using the native Windows virtual environment
call .\.venv\Scripts\activate.bat
streamlit run app.py
