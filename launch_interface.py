#!/usr/bin/env python3
"""
MindAL Revolutionary AI Platform - Interface Launcher
Choose your preferred interface to interact with the revolutionary AI features
"""

import os
import sys
import subprocess
import time
import webbrowser
from typing import Optional

def print_banner():
    """Print the MindAL banner"""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║  🚀 MindAL Revolutionary AI Platform 2025-2030 🚀           ║
    ║                                                              ║
    ║  The Most Advanced AI Platform Ever Created                 ║
    ║                                                              ║
    ║  🌟 Revolutionary Features:                                 ║
    ║     • Quantum-Inspired Neural Architecture                  ║
    ║     • Multi-Modal Fusion with Cross-Modal Reasoning         ║
    ║     • Constitutional AI with Dynamic Alignment              ║
    ║     • Memory-Augmented Neural Networks                      ║
    ║     • Neuromorphic Computing Simulation                     ║
    ║     • Real-Time Adaptation and Meta-Learning                ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def check_dependencies():
    """Check if required dependencies are installed"""
    print("🔍 Checking dependencies...")
    
    required_packages = {
        'streamlit': 'streamlit',
        'fastapi': 'fastapi',
        'uvicorn': 'uvicorn',
        'tkinter': 'tkinter (built-in)'
    }
    
    missing_packages = []
    
    for package, install_name in required_packages.items():
        try:
            if package == 'tkinter':
                import tkinter
            else:
                __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - Install with: pip install {install_name}")
            missing_packages.append(install_name)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Install missing packages to use all interfaces.")
        return False
    
    print("✅ All dependencies available!")
    return True

def launch_tkinter_interface():
    """Launch the Tkinter desktop interface"""
    print("🚀 Launching Tkinter Desktop Interface...")
    
    try:
        # Check if interface.py exists
        if not os.path.exists("interface.py"):
            print("❌ interface.py not found!")
            return False
        
        # Launch the interface
        subprocess.run([sys.executable, "interface.py"])
        return True
        
    except Exception as e:
        print(f"❌ Error launching Tkinter interface: {e}")
        return False

def launch_streamlit_interface():
    """Launch the Streamlit web interface"""
    print("🚀 Launching Streamlit Web Interface...")
    
    try:
        # Check if web_interface.py exists
        if not os.path.exists("web_interface.py"):
            print("❌ web_interface.py not found!")
            return False
        
        # Launch Streamlit
        print("🌐 Starting Streamlit server...")
        print("📱 The interface will open in your browser automatically.")
        print("🔗 If it doesn't open, go to: http://localhost:8501")
        
        # Launch in background
        process = subprocess.Popen([
            sys.executable, "-m", "streamlit", "run", "web_interface.py",
            "--server.port", "8501",
            "--server.headless", "false"
        ])
        
        # Wait a moment for server to start
        time.sleep(3)
        
        # Try to open browser
        try:
            webbrowser.open("http://localhost:8501")
        except:
            pass
        
        print("✅ Streamlit interface launched!")
        print("🛑 Press Ctrl+C to stop the server")
        
        # Wait for process to finish
        try:
            process.wait()
        except KeyboardInterrupt:
            print("\n🛑 Stopping Streamlit server...")
            process.terminate()
        
        return True
        
    except Exception as e:
        print(f"❌ Error launching Streamlit interface: {e}")
        return False

def launch_api_server():
    """Launch the FastAPI server"""
    print("🚀 Launching FastAPI Server...")
    
    try:
        # Check if api_server.py exists
        if not os.path.exists("api_server.py"):
            print("❌ api_server.py not found!")
            return False
        
        print("🌐 Starting FastAPI server...")
        print("📡 API will be available at: http://localhost:8000")
        print("📚 API documentation at: http://localhost:8000/docs")
        print("🛑 Press Ctrl+C to stop the server")
        
        # Launch the server
        subprocess.run([sys.executable, "api_server.py"])
        return True
        
    except Exception as e:
        print(f"❌ Error launching API server: {e}")
        return False

def launch_demo():
    """Launch the revolutionary features demo"""
    print("🚀 Launching Revolutionary Features Demo...")
    
    try:
        # Check if revolutionary_demo.py exists
        if not os.path.exists("examples/revolutionary_demo.py"):
            print("❌ examples/revolutionary_demo.py not found!")
            return False
        
        # Launch the demo
        subprocess.run([sys.executable, "examples/revolutionary_demo.py"])
        return True
        
    except Exception as e:
        print(f"❌ Error launching demo: {e}")
        return False

def show_menu():
    """Show the main menu"""
    print("\n" + "="*60)
    print("🎯 Choose Your Interface:")
    print("="*60)
    print("1. 🖥️  Desktop Interface (Tkinter)")
    print("   - Native desktop application")
    print("   - Fast and responsive")
    print("   - No internet required")
    print()
    print("2. 🌐 Web Interface (Streamlit)")
    print("   - Modern web-based interface")
    print("   - Beautiful UI with real-time updates")
    print("   - Accessible from any browser")
    print()
    print("3. 📡 API Server (FastAPI)")
    print("   - RESTful API for developers")
    print("   - Programmatic access to all features")
    print("   - Interactive API documentation")
    print()
    print("4. 🎬 Revolutionary Features Demo")
    print("   - See all revolutionary features in action")
    print("   - Performance benchmarks and demonstrations")
    print("   - Future roadmap showcase")
    print()
    print("5. 🔧 Setup & Installation")
    print("   - Install dependencies")
    print("   - Configure environment")
    print("   - Run setup scripts")
    print()
    print("0. 🚪 Exit")
    print("="*60)

def setup_installation():
    """Handle setup and installation"""
    print("\n🔧 Setup & Installation Options:")
    print("1. Install Python dependencies")
    print("2. Run revolutionary setup script")
    print("3. Check system requirements")
    print("4. Back to main menu")
    
    choice = input("\nSelect option (1-4): ").strip()
    
    if choice == "1":
        print("📦 Installing Python dependencies...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("✅ Dependencies installed successfully!")
        except Exception as e:
            print(f"❌ Error installing dependencies: {e}")
    
    elif choice == "2":
        print("🚀 Running revolutionary setup script...")
        try:
            if os.path.exists("scripts/setup_revolutionary.sh"):
                subprocess.run(["bash", "scripts/setup_revolutionary.sh"])
            else:
                print("❌ setup_revolutionary.sh not found!")
        except Exception as e:
            print(f"❌ Error running setup script: {e}")
    
    elif choice == "3":
        print("💻 System Requirements Check:")
        print(f"Python version: {sys.version}")
        print(f"Platform: {sys.platform}")
        print(f"Architecture: {sys.maxsize > 2**32 and '64-bit' or '32-bit'}")
        
        # Check available memory (approximate)
        try:
            import psutil
            memory = psutil.virtual_memory()
            print(f"Available RAM: {memory.available / (1024**3):.1f} GB")
        except ImportError:
            print("Install psutil for detailed system info")
    
    elif choice == "4":
        return
    
    input("\nPress Enter to continue...")

def main():
    """Main launcher function"""
    print_banner()
    
    # Check dependencies
    deps_ok = check_dependencies()
    
    while True:
        show_menu()
        
        choice = input("\nEnter your choice (0-5): ").strip()
        
        if choice == "0":
            print("👋 Thank you for using MindAL Revolutionary AI Platform!")
            print("🚀 The future of AI is here!")
            break
        
        elif choice == "1":
            if deps_ok:
                launch_tkinter_interface()
            else:
                print("❌ Please install missing dependencies first (option 5)")
            input("\nPress Enter to continue...")
        
        elif choice == "2":
            if deps_ok:
                launch_streamlit_interface()
            else:
                print("❌ Please install missing dependencies first (option 5)")
            input("\nPress Enter to continue...")
        
        elif choice == "3":
            if deps_ok:
                launch_api_server()
            else:
                print("❌ Please install missing dependencies first (option 5)")
            input("\nPress Enter to continue...")
        
        elif choice == "4":
            launch_demo()
            input("\nPress Enter to continue...")
        
        elif choice == "5":
            setup_installation()
        
        else:
            print("❌ Invalid choice. Please try again.")
            input("\nPress Enter to continue...")

if __name__ == "__main__":
    main()
