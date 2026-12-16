"""Print each .page alone with headless Edge and report how many PDF pages it takes (must be 1)."""
import re, subprocess, os, sys
here = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(here, 'report.html'), encoding='utf-8').read()
edge = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
n = src.count('<div class="page">')
for i in range(n):
    css = '<style>.page{display:none}.page:nth-of-type(%d){display:block}</style></head>' % (i + 1)
    tmp = os.path.join(here, f'_p{i}.html'); open(tmp, 'w', encoding='utf-8').write(src.replace('</head>', css, 1))
    pdf = os.path.join(here, f'_p{i}.pdf')
    subprocess.run([edge, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--user-data-dir=' + os.path.join(os.environ['TEMP'], 'report_edge_profile'), '--print-to-pdf=' + pdf, 'file:///' + tmp.replace('\\', '/')], capture_output=True)
    import time
    for _ in range(120):
        if os.path.exists(pdf) and os.path.getsize(pdf) > 0: time.sleep(1); break
        time.sleep(.5)
    d = open(pdf, 'rb').read(); print(i, len(re.findall(rb'/Type\s*/Page[^s]', d)))
    os.remove(tmp); os.remove(pdf)
