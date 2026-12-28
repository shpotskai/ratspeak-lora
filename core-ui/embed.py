#!/usr/bin/env python3
"""ratspeak-lora: copy Ratspeak Core's screens into Ratspeak's frontend at /core/.

usage: embed.py <ratspeak-core> <Ratspeak>
"""
import pathlib, re, shutil, sys

core = pathlib.Path(sys.argv[1]) / 'dashboard'
dst = pathlib.Path(sys.argv[2]) / 'dashboard' / 'core'
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
shutil.copytree(core / 'static', dst / 'static')
html = (core / 'index.html').read_text(encoding='utf-8')
html = html.replace('"/static/', '"/core/static/')
html = html.replace('<head>', '<head>\n    <script src="/core/lora-frame.js"></script>', 1)
html = html.replace('<body class="', '<body class="lora-in-ratspeak ', 1)
(dst / 'index.html').write_text(html, encoding='utf-8')
shutil.copy(pathlib.Path(__file__).with_name('lora-frame.js'), dst / 'lora-frame.js')
storage = re.compile(r'\b(localStorage|sessionStorage)\b')
changed = 0
for js in (dst / 'static' / 'js').rglob('*.js'):
    if 'vendor' in js.parts or js.name in ('theme.js', 'text_scale.js'):  # one look for both
        continue
    text = js.read_text(encoding='utf-8')
    new = storage.sub(lambda m: 'RS_LORA_LOCAL' if m.group(1) == 'localStorage' else 'RS_LORA_SESSION', text)
    if new != text:
        js.write_text(new, encoding='utf-8')
        changed += 1
assert '"/static/' not in html
print(f'Ratspeak Core screens copied to {dst} ({changed} scripts with storage kept apart)')
