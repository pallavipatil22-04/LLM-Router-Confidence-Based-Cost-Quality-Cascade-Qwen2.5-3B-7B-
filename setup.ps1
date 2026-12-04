# Step 1 setup for the LLM router project
# Run this inside C:\projects\llmrouter with the (venv) active.

Write-Host "=== Python version ==="
python --version

Write-Host "=== Creating folders ==="
New-Item -ItemType Directory -Force -Path data\raw, data\processed, src, eval, notebooks, results | Out-Null

Write-Host "=== Creating .gitignore ==="
Set-Content .gitignore "venv/"
Add-Content .gitignore ".env"
Add-Content .gitignore "__pycache__/"

Write-Host "=== Installing libraries (this can take a few minutes) ==="
pip install pandas numpy scikit-learn sentence-transformers datasets matplotlib tqdm python-dotenv requests

Write-Host "=== Creating check.py ==="
$check = @'
import pandas, numpy, sklearn, datasets, matplotlib, requests
from sentence_transformers import SentenceTransformer
print("All libraries imported successfully")
'@
Set-Content check.py $check

Write-Host "=== Running check.py ==="
python check.py

Write-Host "=== Starting Git ==="
git init

Write-Host "=== Laptop info ==="
$ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
Write-Host "RAM (GB): $ram"
Write-Host "GPU:"
Get-CimInstance Win32_VideoController | Select-Object Name

Write-Host "=== Project folder contents ==="
Get-ChildItem

Write-Host "=== Done. Copy everything shown above and send it to Claude. ==="
