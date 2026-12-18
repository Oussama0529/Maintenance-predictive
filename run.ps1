# Commandes du projet pour Windows PowerShell
# Usage : .\run.ps1 <commande>     (ex. .\run.ps1 train)
param([string]$cmd = "help")

$env:PYTHONPATH = "src"
$env:PYTHONUTF8 = "1"   # force l'UTF-8 (accents) sous Windows

switch ($cmd) {
    "install" { python -m pip install -r requirements.txt }
    "data"    { python scripts\download_data.py }
    "train"   { python -m pdm.train; python scripts\update_readme.py }
    "app"     { streamlit run app\streamlit_app.py }
    "test"    { python -m pytest -q }
    "all"     { python scripts\download_data.py; python -m pdm.train; python scripts\update_readme.py; streamlit run app\streamlit_app.py }
    default {
        Write-Host "Commandes disponibles :"
        Write-Host "  .\run.ps1 install   installe les dependances"
        Write-Host "  .\run.ps1 data      telecharge les donnees NASA"
        Write-Host "  .\run.ps1 train     entraine les modeles et met a jour le README"
        Write-Host "  .\run.ps1 app       lance le dashboard"
        Write-Host "  .\run.ps1 test      lance les tests"
        Write-Host "  .\run.ps1 all       data + train + app"
    }
}
