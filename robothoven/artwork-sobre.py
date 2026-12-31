"""Robothoven share image, sober version: opening bars of the Moonlight Sonata drawn as a piano roll."""
import base64
from playwright.sync_api import sync_playwright
W, H = 1200, 630
BG, IVORY, GOLD = '#11100e', '#f1e9d8', '#c9a45c'
N = {n: i for i, n in enumerate(['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'])}
def p(s): return 12 * (int(s[-1]) + 1) + N[s[:-1]]
G = lambda *t: [[p(x) for x in g.split()] for g in t]
bars = [G(*['G#3 C#4 E4'] * 4), G(*['G#3 C#4 E4'] * 4), G('A3 C#4 E4', 'A3 C#4 E4', 'A3 D4 F#4', 'A3 D4 F#4'),
        G('G#3 C4 F#4', 'G#3 C#4 E4', 'G#3 C#4 D#4', 'F#3 C4 D#4'), G('E3 G#3 C#4', 'G#3 C#4 E4', 'G#3 C#4 E4', 'G#3 C#4 E4'),
        G(*['G#3 D#4 F#4'] * 4), G('G#3 C#4 E4', 'G#3 C#4 E4', 'A3 C#4 F#4', 'A3 C#4 F#4'), G('G#3 B3 E4', 'G#3 B3 E4', 'A3 B3 D#4', 'A3 B3 D#4')]
bass = [(0, 4, 'C#'), (4, 4, 'B'), (8, 2, 'A'), (10, 2, 'F#'), (12, 4, 'G#'), (16, 4, 'C#'), (20, 4, 'C'), (24, 2, 'C#'), (26, 2, 'F#'), (28, 2, 'B'), (30, 2, 'B')]
low = {'C#': 2, 'C': 2, 'B': 1, 'A': 1, 'F#': 1, 'G#': 1}
tune = [(19, .75, 'G#4'), (19.75, .25, 'G#4'), (20, 3, 'G#4'), (23, .75, 'G#4'), (23.75, .25, 'G#4'), (24, 2, 'G#4'), (26, 2, 'A4'), (28, 2, 'G#4'), (30, 1, 'F#4'), (31, 1, 'B4')]
X = lambda b: 1200 / 32 * b
Y = lambda n: 372 - (n - 29) * 7.35
o = []
def bar(b, d, n, c, a=1): o.append(f'<rect x="{X(b)+1:.1f}" y="{Y(n):.1f}" width="{X(d)-2.5:.1f}" height="8" rx="1.5" fill="{c}" opacity="{a}"/>')
for m, bar4 in enumerate(bars):
    for k, tri in enumerate(bar4):
        for j, n in enumerate(tri): bar(4 * m + k + j / 3, 1 / 3, n, IVORY, .92)
for b, d, n in bass:
    for up in (0, 1): bar(b, d, p(n + str(low[n] + up)), IVORY, .5)
for b, d, n in tune: bar(b, d, p(n), GOLD)
f = lambda w, n: base64.b64encode(open(f'f2/package/files/cormorant-garamond-latin-{w}-normal.woff2', 'rb').read()).decode()
grid = ''.join(f'<rect x="{X(4*i):.1f}" y="60" width="1" height="332" fill="{IVORY}" opacity=".13"/>' for i in range(1, 8))
html = f'''<style>@font-face{{font-family:C;font-weight:500;src:url(data:font/woff2;base64,{f(500,0)})}}@font-face{{font-family:C;font-weight:600;src:url(data:font/woff2;base64,{f(600,0)})}}body{{margin:0}}</style>
<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg"><rect width="{W}" height="{H}" fill="{BG}"/>{grid}{''.join(o)}
<text x="600" y="520" text-anchor="middle" font-family="C" font-weight="600" font-size="126" letter-spacing="-1" fill="{IVORY}">Robothoven</text>
<text x="603" y="575" text-anchor="middle" font-family="C" font-weight="500" font-size="30" letter-spacing="1" fill="{GOLD}">Pièces pour piano, composées par une machine</text></svg>'''
with sync_playwright() as q:
    b = q.chromium.launch(executable_path='/opt/pw-browsers/chromium-1243/chrome-linux64/chrome'); g = b.new_page(viewport={'width': W, 'height': H})
    g.set_content(html); g.evaluate('document.fonts.ready'); g.wait_for_timeout(300)
    g.screenshot(path='s2.png'); g.screenshot(path='s2.jpg', type='jpeg', quality=90); b.close()
