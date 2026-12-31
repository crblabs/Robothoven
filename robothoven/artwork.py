"""Robothoven share image: a robot Beethoven whose hair is a piano roll."""
import math, random, base64, sys
from playwright.sync_api import sync_playwright
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
W, H, CX = 1200, 630, 600
INK, CREAM, RED, SKY = '#171c27', '#f6efdf', '#d8303f', '#8fb4c9'
o = []
def rect(x, y, w, h, c, r=0, a=''): o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{c}" {a}/>')
# hair: half-width of the mane at height y, left and right different (swept to the right)
def mane(y):
    t = (y - 26) / 320
    if not 0 <= t <= 1: return None
    b = math.sin(math.pi * min(1, .16 + t * .98)) ** .55
    return CX - (70 + 165 * b) + 26 * math.sin(t * 9), CX + (62 + 190 * b) + 30 * math.sin(t * 8 + 1.7)
y, row = 26, 0
while y < 346:
    l, r = mane(y); l += random.uniform(-34, 18); r += random.uniform(-18, 40)
    x = l
    while x < r:
        w = min(random.choice([26, 40, 58, 84, 120]), r - x)
        if w > 10:
            c = random.choices([CREAM, '#d9ccb0', '#b7a98c', RED, SKY], [60, 22, 10, 6, 5])[0]
            rect(x, y, w - 5, 11, c, 5.5)
        x += w + random.choice([0, 0, 0, 4, 12])
    y += 15; row += 1
# coat, scarf
o.append(f'<path d="M{CX-250} 474 Q{CX-215} 392 {CX-92} 374 L{CX+92} 374 Q{CX+215} 392 {CX+250} 474 Z" fill="#2c3547"/>')
o.append(f'<path d="M{CX-104} 372 L{CX} 474 L{CX-72} 474 L{CX-150} 398 Z M{CX+104} 372 L{CX} 474 L{CX+72} 474 L{CX+150} 398 Z" fill="#3b465c"/>')
o.append(f'<path d="M{CX-92} 350 L{CX+92} 350 L{CX+104} 388 L{CX+30} 408 L{CX+46} 474 L{CX-46} 474 L{CX-30} 408 L{CX-104} 388 Z" fill="{RED}"/>')
o.append(f'<path d="M{CX-30} 408 L{CX} 392 L{CX+30} 408 L{CX} 424 Z" fill="#a81f2e"/>')
# head
o.append(f'<path d="M{CX-116} 150 Q{CX-116} 122 {CX-88} 122 L{CX+88} 122 Q{CX+116} 122 {CX+116} 150 L{CX+110} 312 Q{CX+106} 362 {CX+58} 366 L{CX-58} 366 Q{CX-106} 362 {CX-110} 312 Z" fill="#94a7b1" stroke="{INK}" stroke-width="9"/>')
for s in (-1, 1):
    rect(CX + s * 128 - 14, 212, 28, 58, '#b7a98c', 8, f'stroke="{INK}" stroke-width="7"')
    ex = CX + s * 52
    o.append(f'<circle cx="{ex}" cy="232" r="33" fill="{INK}"/><circle cx="{ex}" cy="232" r="21" fill="{SKY}"/><circle cx="{ex}" cy="234" r="10" fill="{INK}"/><circle cx="{ex+7}" cy="225" r="5" fill="#fff"/>')
    o.append(f'<path d="M{CX+s*14} 212 L{CX+s*98} 178 L{CX+s*100} 198 L{CX+s*18} 232 Z" fill="{INK}"/>')         # frown
    o.append(f'<circle cx="{CX+s*92}" cy="334" r="5" fill="{INK}" opacity=".45"/>')
o.append(f'<path d="M{CX-9} 250 L{CX+9} 250 L{CX+15} 282 L{CX-15} 282 Z" fill="#6c818d"/>')
# mouth: one octave of keys, corners down
mx, mw = CX - 63, 18
rect(mx - 6, 298, 7 * mw + 12, 44, INK, 8)
for i in range(7): rect(mx + i * mw + 1, 303, mw - 2, 34, CREAM, 2)
for i in (0, 1, 3, 4, 5): rect(mx + (i + 1) * mw - 5.5, 303, 11, 20, INK, 1)
# forelock: bars falling on the forehead
rect(CX - 128, 112, 256, 17, INK)
for yy, bars in [(116, [(-130, 58), (-66, 90), (30, 50), (86, 46)]), (131, [(-128, 84), (-38, 44), (12, 66), (84, 46)]), (146, [(-132, 62), (-64, 40), (52, 30), (88, 46)]), (161, [(-138, 52), (98, 40)]), (176, [(-140, 34), (112, 30)])]:
    for x, w in bars: rect(CX + x, yy, w - 5, 11, random.choice([CREAM, CREAM, CREAM, '#d9ccb0']), 5.5)
font = base64.b64encode(open('f/package/files/bodoni-moda-latin-800-normal.woff2', 'rb').read()).decode()
stars = ''.join(f'<rect x="0" y="{26+i*15*2}" width="{W}" height="1" fill="#242b3a"/>' for i in range(15))
html = f'''<style>@font-face{{font-family:B;src:url(data:font/woff2;base64,{font})}}body{{margin:0}}</style>
<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg"><rect width="{W}" height="{H}" fill="{INK}"/>{stars}{''.join(o)}
<rect y="474" width="{W}" height="156" fill="{RED}"/><text x="{CX}" y="584" text-anchor="middle" font-family="B" font-size="106" fill="{CREAM}" textLength="590" lengthAdjust="spacingAndGlyphs">Robothoven</text></svg>'''
with sync_playwright() as p:
    b = p.chromium.launch(executable_path='/opt/pw-browsers/chromium-1243/chrome-linux64/chrome'); g = b.new_page(viewport={'width': W, 'height': H})
    g.set_content(html); g.evaluate('document.fonts.ready'); g.wait_for_timeout(300)
    g.screenshot(path='share.png'); g.screenshot(path='share.jpg', type='jpeg', quality=88); b.close()
