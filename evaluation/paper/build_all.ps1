# Build both PDFs and refuse to finish if the layout check fails.
#
#   pwsh -File evaluation/paper/build_all.ps1
#
# Full paper  -> submission/draft_en.pdf      (24 tables, 7 figures)
# Workshop cut -> submission/draft_workshop.pdf (3 tables, 1 figure)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $here
try {
    python build_tables.py      | Out-Null
    python make_tables_en.py    | Out-Null
    python make_latex.py        | Out-Null
    Push-Location submission
    pdflatex -interaction=nonstopmode draft_en.tex | Out-Null
    pdflatex -interaction=nonstopmode draft_en.tex | Out-Null
    Pop-Location

    $env:DGRRT_SRC = "draft_workshop.md"
    $env:DGRRT_OUT = "submission\draft_workshop.tex"
    $env:DGRRT_APPENDIX = "0"
    $env:DGRRT_RENUMBER = "21:1,20:2,25:3,22:2"
    python make_latex.py | Out-Null
    Remove-Item Env:DGRRT_SRC, Env:DGRRT_OUT, Env:DGRRT_APPENDIX, Env:DGRRT_RENUMBER
    Push-Location submission
    pdflatex -interaction=nonstopmode draft_workshop.tex | Out-Null
    pdflatex -interaction=nonstopmode draft_workshop.tex | Out-Null
    Pop-Location

    $fail = 0
    python layout_check.py submission/draft_en.pdf --expect-tables 24 --expect-figures 7
    if ($LASTEXITCODE -ne 0) { $fail = 1 }
    python layout_check.py submission/draft_workshop.pdf --expect-tables 3 --expect-figures 1
    if ($LASTEXITCODE -ne 0) { $fail = 1 }

    if ($fail -ne 0) {
        Write-Host "`nLAYOUT CHECK FAILED - do not submit this build." -ForegroundColor Red
        exit 1
    }
    Write-Host "`nBoth builds pass the layout check." -ForegroundColor Green
}
finally {
    Pop-Location
}
