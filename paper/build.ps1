# Build the Computers and Electronics in Agriculture manuscript.
#
# IMPORTANT: uses `bibtexu` (Unicode-aware BibTeX), NOT the default `bibtex`.
# MiKTeX's default BibTeX is byte-oriented: when it reduces multi-byte UTF-8
# first names (e.g. "Ç" = C3 87) to initials it keeps only the first byte,
# producing an invalid UTF-8 sequence in main.bbl and a fatal
# "Invalid UTF-8 byte sequence" pdflatex error. `bibtexu` handles UTF-8
# correctly; the Turkish author names (Suiçmez, Yılmaz, Erdoğan, Sönmez)
# then render properly under the T1-encoded Computer Modern fonts.
#
# Build sequence: pdflatex -> bibtexu -> pdflatex -> pdflatex
param([switch]$Clean)
Set-Location $PSScriptRoot
if ($Clean) {
    Remove-Item main.aux, main.bbl, main.blg, main.out, main.log, main.pdf, main.spl -ErrorAction SilentlyContinue
}
pdflatex -interaction=nonstopmode main.tex | Out-Null
bibtexu main | Out-Null
pdflatex -interaction=nonstopmode main.tex | Out-Null
$final = pdflatex -interaction=nonstopmode -halt-on-error main.tex 2>&1 | Select-Object -Last 2
$final
$fatal = (Select-String -Path main.log -Pattern '^!' | Measure-Object).Count
$over  = (Select-String -Path main.log -Pattern 'Overfull \\hbox' | Measure-Object).Count
$undef = (Select-String -Path main.log -Pattern 'Citation.*undefined' | Measure-Object).Count
Write-Host "fatal=$fatal overfull=$over undefined-citations=$undef"