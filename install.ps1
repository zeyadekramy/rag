# PowerShell script to install all dependencies
Write-Host "Installing RAG Chatbot Dependencies..." -ForegroundColor Green

# Uninstall conflicting packages
Write-Host "`nStep 1: Cleaning up old packages..." -ForegroundColor Yellow
pip uninstall -y langchain langchain-community langchain-core langchain-text-splitters langchain-huggingface transformers torch sentence-transformers huggingface-hub

# Install PyTorch first (stable version)
Write-Host "`nStep 2: Installing PyTorch..." -ForegroundColor Yellow
pip install torch==2.5.1

# Install transformers
Write-Host "`nStep 3: Installing Transformers..." -ForegroundColor Yellow
pip install transformers==4.47.1

# Install all other requirements
Write-Host "`nStep 4: Installing other dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt

Write-Host "`n✅ Installation complete!" -ForegroundColor Green
Write-Host "`nNext steps:" -ForegroundColor Cyan
Write-Host "1. Make sure you have a .env file with: HUGGINGFACEHUB_API_TOKEN=your_token_here"
Write-Host "2. Run: streamlit run app.py"
