#!/usr/bin/env python3
"""
Quick start script for Project Nova Streamlit App
"""

import subprocess
import sys
import os

def main():
    print("🚀 Starting Project Nova - Equitable Credit Scoring Engine")
    print("=" * 60)
    
    # Check if requirements are installed
    try:
        import streamlit
        print("✅ Streamlit is installed")
    except ImportError:
        print("❌ Streamlit not found. Installing requirements...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    
    # Run the app
    print("\n🌐 Launching Streamlit app...")
    print("📱 The app will open in your default browser")
    print("🔗 Local URL: http://localhost:8501")
    print("\nPress Ctrl+C to stop the app")
    
    # Run streamlit
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", "app.py",
        "--server.port", "8501",
        "--server.headless", "false"
    ])

if __name__ == "__main__":
    main()
