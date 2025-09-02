"""
Simplified Setup Script for AI Stock Level Prediction System
"""
import os
import sys
import subprocess
from pathlib import Path


def main():
    """Main setup function"""
    print("AI Stock Level Prediction System - Simplified Setup")
    print("=" * 60)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    else:
        print(f"Python version: {sys.version}")
    
    # Create logs directory
    Path('logs').mkdir(exist_ok=True)
    print("Created logs directory")
    
    # Install dependencies
    print("Installing dependencies...")
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ])
        print("Dependencies installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"Failed to install dependencies: {e}")
        return False
    
    # Test imports
    print("Testing module imports...")
    required_modules = [
        'pandas', 'numpy', 'prophet', 'pyairtable', 'schedule'
    ]
    
    failed_imports = []
    for module in required_modules:
        try:
            __import__(module)
            print(f"  {module} - OK")
        except ImportError as e:
            print(f"  {module} - FAILED: {e}")
            failed_imports.append(module)
    
    if failed_imports:
        print(f"{len(failed_imports)} modules failed to import")
        return False
    
    # Test Airtable connection
    print("Testing Airtable connection...")
    try:
        from airtable_client import AirtableClient
        
        client = AirtableClient()
        success = client.test_connection()
        
        if success:
            print("Airtable connection successful")
        else:
            print("Airtable connection failed")
            print("   Please check your API token and base configuration")
            return False
            
    except Exception as e:
        print(f"Connection test error: {e}")
        return False
    
    print("\nSetup completed successfully!")
    print("\nUsage:")
    print("   python main_simplified.py          # Run once")
    print("   python main_simplified.py --test   # Test connection")
    print("   python main_simplified.py --schedule # Start monthly scheduler")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
