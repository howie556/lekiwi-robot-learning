$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$prof = Join-Path $env:TEMP "report_edge_profile"
Start-Process -FilePath $edge -ArgumentList '--headless=new','--disable-gpu','--no-pdf-header-footer',"--user-data-dir=$prof","--print-to-pdf=$here\report.pdf","file:///$($here -replace '\\','/')/report.html" -Wait
