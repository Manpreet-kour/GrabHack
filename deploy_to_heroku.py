#!/usr/bin/env python3
"""
Automated Heroku Deployment Script for Project Nova
"""

import subprocess
import sys
import os
import time

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n🔄 {description}...")
    print(f"Command: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully!")
        if result.stdout:
            print(f"Output: {result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed!")
        print(f"Error: {e.stderr}")
        return False

def main():
    print("🚀 Project Nova - Heroku Deployment Script")
    print("=" * 50)
    
    # Check if git is initialized
    if not os.path.exists('.git'):
        print("\n📁 Initializing Git repository...")
        if not run_command("git init", "Git initialization"):
            print("❌ Failed to initialize Git. Please install Git first.")
            return
        
        if not run_command("git add .", "Adding files to Git"):
            return
        
        if not run_command('git commit -m "Initial commit: Project Nova Streamlit App"', "Initial commit"):
            return
    else:
        print("✅ Git repository already exists")
    
    # Check if Heroku CLI is installed
    try:
        subprocess.run(["heroku", "--version"], check=True, capture_output=True)
        print("✅ Heroku CLI is installed")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("❌ Heroku CLI not found!")
        print("Please install Heroku CLI from: https://devcenter.heroku.com/articles/heroku-cli")
        return
    
    # Get app name from user
    app_name = input("\n📝 Enter your Heroku app name (or press Enter for auto-generated): ").strip()
    
    if app_name:
        create_command = f"heroku create {app_name}"
    else:
        create_command = "heroku create"
    
    # Create Heroku app
    if not run_command(create_command, "Creating Heroku app"):
        return
    
    # Set buildpack
    if not run_command("heroku buildpacks:set heroku/python", "Setting Python buildpack"):
        return
    
    # Deploy to Heroku
    print("\n🚀 Deploying to Heroku...")
    print("This may take several minutes...")
    
    if not run_command("git push heroku main", "Deploying to Heroku"):
        print("\n❌ Deployment failed!")
        print("Check the logs with: heroku logs --tail")
        return
    
    # Open the app
    print("\n🌐 Opening your deployed app...")
    run_command("heroku open", "Opening app in browser")
    
    print("\n🎉 Deployment completed successfully!")
    print("\n📱 Your app is now live on Heroku!")
    print("🔗 Check the URL above or run: heroku info")
    print("\n📋 Useful commands:")
    print("  - View logs: heroku logs --tail")
    print("  - Restart app: heroku restart")
    print("  - Check status: heroku ps")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️ Deployment cancelled by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        print("Please check the error and try again")
