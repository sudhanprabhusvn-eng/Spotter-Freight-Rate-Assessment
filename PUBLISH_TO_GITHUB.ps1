$ErrorActionPreference = 'Stop'

$repoUrl = 'https://github.com/sudhanprabhusvn-eng/Spotter-Freight-Rate-Assessment.git'

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw 'Git was not found. Install Git for Windows, reopen PowerShell, and run this script again.'
}

Set-Location -LiteralPath $PSScriptRoot

git init -b main
git add --all
Write-Host "`nFiles staged for the assessment repository:" -ForegroundColor Cyan
git status --short

git commit -m 'Submit Spotter freight rate prediction assessment'

$existingRemotes = @(git remote)
if ($existingRemotes -contains 'origin') {
    git remote set-url origin $repoUrl
} else {
    git remote add origin $repoUrl
}

git push -u origin main
Write-Host "`nPublished repository: https://github.com/sudhanprabhusvn-eng/Spotter-Freight-Rate-Assessment" -ForegroundColor Green
