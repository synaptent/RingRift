#!/bin/bash
# Setup script for RingRift AI Service
# Creates virtual environment and installs dependencies

set -e  # Exit on error

echo "🔧 Setting up RingRift AI Service..."

# Stop unless the given Python is new enough; the required packages can't be installed on older ones
require_python_311() {
    "$1" -c 'import sys; sys.exit(sys.version_info < (3, 11))' && return
    echo "❌ RingRift's AI service needs Python 3.11 or newer. $1 is $("$1" --version 2>/dev/null || echo missing)."
    echo "$2"
    exit 1
}

# Another Python can be named: PYTHON=python3.11 ./setup.sh
PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" &> /dev/null; then
    echo "❌ $PYTHON is not installed. Please install Python 3.11 or newer."
    exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    require_python_311 "$PYTHON" "If a newer one is installed, name it, for example: PYTHON=python3.11 ./setup.sh"
    echo "📦 Creating virtual environment..."
    "$PYTHON" -m venv venv
    echo "✅ Virtual environment created"
else
    echo "✅ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔌 Activating virtual environment..."
source venv/bin/activate
# By its path: if this Python was removed, the name alone would find the system's
require_python_311 venv/bin/python "Please rename the folder venv, then run ./setup.sh again."
echo "✅ Using $(python --version)"

# Upgrade pip
echo "📦 Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "📦 Installing dependencies from requirements-dev.txt..."
pip install -r requirements-dev.txt

echo ""
echo "✅ Setup complete!"
echo ""
echo "To start the AI service, run:"
echo "  ./run.sh"
echo ""
echo "Or manually:"
echo "  source venv/bin/activate"
echo "  python -m uvicorn app.main:app --reload --port 8001"
echo ""
