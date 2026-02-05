#!/bin/bash
# Concept-Centered Semantic Network Analysis - Unix Run Script

echo "============================================================"
echo "Concept-Centered Semantic Network Analysis"
echo "============================================================"

# Activate virtual environment if exists
if [ -f "venv/bin/activate" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
fi

# Install dependencies
echo "Checking dependencies..."
pip install -r requirements.txt --quiet

# Download spaCy model if needed
python -c "import spacy; spacy.load('en_core_web_sm')" 2>/dev/null || {
    echo "Downloading spaCy model..."
    python -m spacy download en_core_web_sm
}

# Generate institution mapping if not exists
if [ ! -f "data/institutions_groups.csv" ]; then
    echo "Generating institution mapping..."
    python scripts/generate_institution_mapping.py
fi

# Prepare data (download documents)
echo ""
echo "Step 1: Preparing data (downloading documents)..."
python scripts/prepare_data.py --max-docs 100

# Run the main pipeline
echo ""
echo "Step 2: Running analysis pipeline..."
python -m src.run_pipeline --window 8 --threshold 2 --top-percent 0.15

echo ""
echo "============================================================"
echo "Analysis complete! Check the outputs folder."
echo "============================================================"

