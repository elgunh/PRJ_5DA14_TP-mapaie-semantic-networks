@echo off
REM Concept-Centered Semantic Network Analysis - Windows Run Script

echo ============================================================
echo Concept-Centered Semantic Network Analysis
echo ============================================================

REM Check if virtual environment exists
if exist "venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
)

REM Install dependencies if needed
echo Checking dependencies...
pip install -r requirements.txt --quiet

REM Download spaCy model if needed
python -c "import spacy; spacy.load('en_core_web_sm')" 2>nul || (
    echo Downloading spaCy model...
    python -m spacy download en_core_web_sm
)

REM Generate institution mapping if not exists
if not exist "data\institutions_groups.csv" (
    echo Generating institution mapping...
    python scripts\generate_institution_mapping.py
)

REM Prepare data (download documents)
echo.
echo Step 1: Preparing data (downloading documents)...
python scripts\prepare_data.py --max-docs 100

REM Run the main pipeline
echo.
echo Step 2: Running analysis pipeline...
python -m src.run_pipeline --window 8 --threshold 2 --top-percent 0.15

echo.
echo ============================================================
echo Analysis complete! Check the outputs folder.
echo ============================================================
pause

