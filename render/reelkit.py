"""reelkit: build a finished 'The Money Behind It' Reel from a JSON spec.

python3 reelkit.py setup                 # install voice + model (once per machine)
python3 reelkit.py preview spec.json     # contact sheet of key frames -> <slug>_preview.png
python3 reelkit.py render spec.json      # -> <slug>.mp4, <slug>_cover.png, <slug>_caption.txt

Spec format: see SPEC.md.
"""
import sys, os, json, math, re, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

KIT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.expanduser("~/.reelkit")
W, H, FPS, SR = 1080, 1920, 30, 24000
_RF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts")
F = (_RF + "/") if os.path.exists(os.path.join(_RF, "InterDisplay-Black.otf")) else "/usr/share/fonts/opentype/inter/"
WEIGHTS = {"black": F + "InterDisplay-Black.otf", "xbold": F + "InterDisplay-ExtraBold.otf", "semi": F + "Inter-SemiBold.otf"}
EMOJI = os.path.join(_RF, "NotoColorEmoji.ttf") if os.path.exists(os.path.join(_RF, "NotoColorEmoji.ttf")) else "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
BG = (11, 11, 15)
COLORS = {"white": (245, 245, 240), "gray": (150, 150, 158), "red": (255, 64, 64), "green": (46, 214, 120),
          "slate": (70, 74, 88), "yellow": (250, 204, 21)}
GAP, LEAD, TAIL = 0.2, 0.12, 0.4
_fc = {}

def font(path, size):
    k = (path, size)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(path, size)
    return _fc[k]

def col(c):
    return COLORS[c] if isinstance(c, str) else tuple(c)

# ---------------- setup ----------------
def setup():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages",
                    "kokoro-onnx", "soundfile", "scipy", "opencv-python-headless"], check=False)
    os.makedirs(MODEL_DIR, exist_ok=True)
    base = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
    for fn in ["kokoro-v1.0.onnx", "voices-v1.0.bin"]:
        p = os.path.join(MODEL_DIR, fn)
        if not os.path.exists(p) or os.path.getsize(p) < 1_000_000:
            subprocess.run(["curl", "-sSL", "-o", p, base + fn], check=True)
    print("setup ok")

# ---------------- text ----------------
TOK = re.compile(r"\[(red|green|gray|white|yellow):([^\]]+)\]")

def parse_rich(text, base):
    """'Fees = [green:~64%] of profit' -> [(word, color)]"""
    out, pos = [], 0
    for m in TOK.finditer(text):
        chunk = text[pos:m.start()]
        if out and chunk and not chunk[0].isspace():
            # punctuation glued to the previous colored word stays on its line
            lead = chunk.split()[0] if chunk.split() else ""
            out[-1] = (out[-1][0] + lead, out[-1][1])
            chunk = chunk[len(lead):]
        for w in chunk.split():
            out.append((w, base))
        for w in m.group(2).split():
            out.append((w, col(m.group(1))))
        pos = m.end()
    tail = text[pos:]
    if out and tail and not tail[0].isspace() and tail.split():
        lead = tail.split()[0]
        out[-1] = (out[-1][0] + lead, out[-1][1])
        tail = tail[len(lead):]
    for w in tail.split():
        out.append((w, base))
    return out

def text_img(text, size, weight="black", color="white", maxw=900, spacing=1.14):
    f = font(WEIGHTS[weight], size)
    words = parse_rich(text, col(color))
    sp = f.getlength(" ")
    rows, cur, cw = [], [], 0
    for w, c in words:
        wl = f.getlength(w)
        if cur and cw + sp + wl > maxw:
            rows.append(cur); cur, cw = [], 0
        cur.append((w, c, wl)); cw += (sp if len(cur) > 1 else 0) + wl
    if cur:
        rows.append(cur)
    lh = int(size * spacing)
    img = Image.new("RGBA", (maxw + 60, lh * len(rows) + size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, r in enumerate(rows):
        rw = sum(x[2] for x in r) + sp * (len(r) - 1)
        x = (img.width - rw) / 2
        for w, c, wl in r:
            d.text((x, 10 + i * lh), w, font=f, fill=c)
            x += wl + sp
    return img.crop(img.getbbox())

def emoji_img(e, size):
    f = font(EMOJI, 109)
    im = Image.new("RGBA", (160 * max(1, len(e)), 160), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((10, 10), e, font=f, embedded_color=True)
    im = im.crop(im.getbbox())
    s = size / im.height
    return im.resize((max(1, int(im.width * s)), size), Image.LANCZOS)

def tag_img(text, color="red", size=110, angle=-8):
    f = font(WEIGHTS["black"], size)
    im = Image.new("RGBA", (int(f.getlength(text) + 90), int(size * 1.45)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, im.width - 1, im.height - 1), radius=26, fill=col(color))
    d.text((45, size * 0.18), text, font=f, fill=(255, 255, 255))
    return im.rotate(angle, resample=Image.BICUBIC, expand=True)

def quote_img(text, color="red", size=74, maxw=800):
    q = text_img(text, size, "xbold", "white", maxw=maxw, spacing=1.18)
    pad = 60
    im = Image.new("RGBA", (q.width + pad * 2, q.height + pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    tint = tuple(int(v * 0.12 + 14) for v in col(color))
    d.rounded_rectangle((0, 0, im.width - 1, im.height - 1), radius=34, fill=tint, outline=col(color), width=6)
    im.alpha_composite(q, (pad, pad))
    return im

def arrow_img(length=90):
    im = Image.new("RGBA", (60, length), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle((25, 0, 35, length - 28), fill=COLORS["gray"])
    d.polygon([(5, length - 32), (55, length - 32), (30, length - 1)], fill=COLORS["gray"])
    return im

def make_bg(brand):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    for x in range(0, W, 60):
        d.line((x, 0, x, H), fill=(19, 20, 27))
    for y in range(0, H, 60):
        d.line((0, y, W, y), fill=(19, 20, 27))
    f = font(WEIGHTS["xbold"], 30)
    tw = f.getlength(brand)
    d.rounded_rectangle(((W - tw) / 2 - 22, 150, (W + tw) / 2 + 22, 202), radius=26, outline=COLORS["green"], width=3)
    d.text(((W - tw) / 2, 157), brand, font=f, fill=COLORS["green"])
    return im.convert("RGBA")

# ---------------- animation ----------------
def ease(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3

class Static:
    def __init__(self, img, cx, cy, t0, anim):
        self.img, self.cx, self.cy, self.t0, self.anim = img, cx, cy, t0, anim
    def draw(self, fr, t):
        if t < self.t0:
            return
        p = 1.0 if self.anim == "none" else ease((t - self.t0) / 0.35)
        img, dy = self.img, 0
        if self.anim == "up":
            dy = int((1 - p) * 40)
        elif self.anim == "pop" and p < 1:
            sc = 0.6 + 0.4 * p + 0.08 * math.sin(p * math.pi)
            img = img.resize((max(1, int(img.width * sc)), max(1, int(img.height * sc))), Image.BILINEAR)
        if p < 1:
            img = img.copy(); img.putalpha(img.getchannel("A").point(lambda v: int(v * p)))
        fr.alpha_composite(img, (int(self.cx - img.width / 2), int(self.cy - img.height / 2 + dy)))

class Dynamic:
    def __init__(self, fn, cx, cy, t0):
        self.fn, self.cx, self.cy, self.t0 = fn, cx, cy, t0
    def draw(self, fr, t):
        if t < self.t0:
            return
        img = self.fn(t - self.t0)
        fr.alpha_composite(img, (int(self.cx - img.width / 2), int(self.cy - img.height / 2)))

def counter_fn(e):
    a, b, fmt = float(e["from"]), float(e["to"]), e.get("fmt", "{:,.0f}")
    size, color = e.get("size", 220), e.get("c", "red")
    def fn(t):
        v = a + (b - a) * ease(t / 1.4)
        return text_img(fmt.format(v), size, "black", color, maxw=1000)
    return fn

def bar_fn(e):
    frac, color = float(e["frac"]), e.get("c", "green")
    def fn(t):
        p = ease(t / 0.9)
        im = Image.new("RGBA", (900, 190), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.text((0, 0), e["label"], font=font(WEIGHTS["semi"], 44), fill=COLORS["gray"])
        bw = int(880 * frac * p)
        d.rounded_rectangle((0, 70, max(30, bw), 170), radius=18, fill=col(color))
        f = font(WEIGHTS["black"], 66)
        vt = e["value"]
        if bw >= 600:
            d.text((bw - f.getlength(vt) - 24, 82), vt, font=f, fill=COLORS["white"])
        else:
            d.text((max(30, bw) + 20, 82), vt, font=f, fill=col(color) if color != "slate" else COLORS["white"])
        return im
    return fn

def build_el(e, starts):
    at = e.get("at", 0)
    if isinstance(at, list):
        t0 = starts[at[0]] - LEAD + (at[1] if len(at) > 1 else 0)
    else:
        t0 = float(at)
    t0 = max(0.0, t0)
    cx, cy = W // 2 + e.get("x", 0), e["y"]
    anim = e.get("anim", "up")
    k = e["t"]
    if k == "text":
        img = text_img(e["text"], e.get("size", 80), e.get("w", "black"), e.get("c", "white"), e.get("maxw", 900))
    elif k == "emoji":
        img = emoji_img(e["e"], e.get("size", 260)); anim = e.get("anim", "pop")
    elif k == "tag":
        img = tag_img(e["text"], e.get("c", "red"), e.get("size", 110)); anim = e.get("anim", "pop")
    elif k == "quote":
        img = quote_img(e["text"], e.get("c", "red"), e.get("size", 74)); anim = e.get("anim", "pop")
    elif k == "arrow":
        img = arrow_img(e.get("len", 90))
    elif k == "counter":
        return Dynamic(counter_fn(e), cx, cy, t0), t0
    elif k == "bar":
        return Dynamic(bar_fn(e), cx, cy, t0), t0
    else:
        raise ValueError("unknown element " + k)
    return Static(img, cx, cy, t0, anim), t0

# ---------------- audio ----------------
def tts(spec):
    import soundfile as sf
    from kokoro_onnx import Kokoro
    k = Kokoro(os.path.join(MODEL_DIR, "kokoro-v1.0.onnx"), os.path.join(MODEL_DIR, "voices-v1.0.bin"))
    # Brand voice (chosen by Devon, Dec 22 2026): 60% am_michael + 40% am_puck, polished.
    # Set "voice_override" in a spec only to test another Kokoro voice.
    voice = spec.get("voice_override") or (0.6 * k.get_voice_style("am_michael") + 0.4 * k.get_voice_style("am_puck"))
    speed = min(float(spec.get("speed", 1.12)), 1.14)
    timing, audio = [], []
    for sc in spec["scenes"]:
        t, starts, parts = LEAD, [], [np.zeros(int(LEAD * SR), np.float32)]
        for line in sc["lines"]:
            s, _ = k.create(line, voice=voice, speed=speed, lang="en-us")
            idx = np.where(np.abs(s) > 0.01)[0]
            if len(idx):
                s = s[max(0, idx[0] - 240): idx[-1] + 480]
            starts.append(t); parts.append(s.astype(np.float32)); t += len(s) / SR
            parts.append(np.zeros(int(GAP * SR), np.float32)); t += GAP
        dur = round((t - GAP + TAIL + sc.get("hold", 0)) * FPS) / FPS
        a = np.concatenate(parts); n = int(round(dur * SR))
        audio.append(np.pad(a, (0, max(0, n - len(a))))[:n])
        timing.append({"dur": dur, "starts": starts})
    v = polish(np.concatenate(audio))
    return v / (np.abs(v).max() + 1e-6) * 0.89, timing

VOICE_FILTER = ("highpass=f=80,equalizer=f=200:t=q:w=1:g=-2,equalizer=f=3500:t=q:w=1.2:g=3,"
                "acompressor=threshold=-20dB:ratio=3:attack=5:release=80:makeup=3,aecho=0.8:0.85:22:0.08")

def polish(v):
    """Studio-style EQ, compression and a touch of room on the voice (same length out)."""
    import soundfile as sf, tempfile
    d = tempfile.mkdtemp()
    a, b = os.path.join(d, "in.wav"), os.path.join(d, "out.wav")
    sf.write(a, v.astype(np.float32), SR)
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a, "-af", VOICE_FILTER, "-ar", str(SR), "-ac", "1", b])
    if r.returncode != 0:
        return v
    w, _ = sf.read(b, dtype="float32")
    if w.ndim > 1: w = w.mean(axis=1)
    return np.pad(w, (0, max(0, len(v) - len(w))))[:len(v)]

def music_bed(N, seed):
    from scipy.signal import lfilter
    rng = np.random.default_rng(seed)
    progs = [[[57, 60, 64, 67], [53, 57, 60, 64], [48, 55, 59, 64], [55, 59, 62, 64]],
             [[50, 53, 57, 60], [55, 59, 62, 65], [48, 52, 55, 59], [57, 60, 64, 67]],
             [[52, 55, 59, 62], [48, 52, 55, 59], [55, 59, 62, 66], [50, 54, 57, 61]]]
    chords = progs[seed % len(progs)]
    bpm = 82 + (seed % 3) * 4; beat = 60 / bpm; bar = 4 * beat
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    music = np.zeros(N, np.float32); L = int(bar * SR); seg = np.arange(L) / SR
    env = np.minimum(1, np.arange(L) / (0.3 * SR)) * np.minimum(1, (L - np.arange(L)) / (0.4 * SR))
    for b in range(int(np.ceil(N / L)) + 1):
        ch = chords[b % 4]; pad = np.zeros(L, np.float32)
        for m in ch:
            f = hz(m)
            pad += (np.sin(2*np.pi*f*seg) + 0.3*np.sin(4*np.pi*f*seg+0.4) + 0.12*np.sin(6*np.pi*f*seg)) * 0.6
            pad += 0.25 * np.sin(2*np.pi*f*1.004*seg)
        piece = (pad * 0.09 + 0.12 * np.sin(2*np.pi*hz(ch[0]-12)*seg)) * env
        s0 = b * L; e0 = min(N, s0 + L)
        if s0 < N:
            music[s0:e0] += piece[:e0 - s0]
    kl = int(0.25*SR); kt = np.arange(kl)/SR
    kick = np.sin(2*np.pi*(50 + 90*np.exp(-kt*25))*kt) * np.exp(-kt*12) * 0.55
    hl = int(0.05*SR); hat = rng.standard_normal(hl) * np.exp(-np.arange(hl)/SR*90) * 0.05
    hat = hat - np.convolve(hat, np.ones(8)/8, "same")
    sl = int(0.18*SR); sn = np.convolve(rng.standard_normal(sl) * np.exp(-np.arange(sl)/SR*22) * 0.09, np.ones(4)/4, "same")
    def put(sig, at):
        i = int(at*SR)
        if i < N:
            j = min(N, i+len(sig)); music[i:j] += sig[:j-i]
    t, n = 0.0, 0
    while t < N/SR:
        if n % 4 in (0, 2): put(kick, t)
        if n % 4 in (1, 3): put(sn, t)
        put(hat, t); put(hat*0.6, t + beat/2); t += beat; n += 1
    music = lfilter([0.25], [1, -0.75], music).astype(np.float32)
    return music / (np.abs(music).max() + 1e-6)

def sfx_bank(seed=3):
    from scipy.signal import lfilter
    rng = np.random.default_rng(seed)
    wl = int(0.35*SR); wt = np.arange(wl)/SR
    whoosh = lfilter([0.08], [1, -0.92], rng.standard_normal(wl)) * np.sin(np.pi*wt/wt[-1])**2 * 0.55
    dl = int(0.6*SR); dt = np.arange(dl)/SR
    ding = (np.sin(2*np.pi*1568*dt) + 0.5*np.sin(2*np.pi*2349*dt)) * np.exp(-dt*7) * 0.18
    pl = int(0.08*SR); pt = np.arange(pl)/SR
    pop = np.sin(2*np.pi*(900-5000*pt)*pt) * np.exp(-pt*45) * 0.25
    return {"whoosh": whoosh.astype(np.float32), "ding": ding.astype(np.float32), "pop": pop.astype(np.float32)}

def mix(voice, events, seed):
    N = len(voice)
    music = music_bed(N, seed)
    env = np.convolve(np.abs(voice), np.ones(int(0.12*SR))/int(0.12*SR), "same")
    gain = 0.20 - 0.12 * np.clip(env / 0.02, 0, 1)
    gain = np.convolve(gain, np.ones(int(0.2*SR))/int(0.2*SR), "same")
    bed = music * gain
    fi, fo = int(0.4*SR), int(1.2*SR)
    bed[:fi] *= np.linspace(0, 1, fi); bed[-fo:] *= np.linspace(1, 0, fo)
    bank = sfx_bank(); fx = np.zeros(N, np.float32)
    for name, at in events:
        i = int(at * SR)
        if 0 <= i < N:
            s = bank[name]; j = min(N, i + len(s)); fx[i:j] += s[:j-i]
    m = voice + bed + fx
    return m / (np.abs(m).max() + 1e-6) * 0.95

# ---------------- render ----------------
def frame(bg, els, t):
    import cv2
    fr = bg.copy()
    for e in els:
        e.draw(fr, t)
    z = 1.0 + 0.006 * t
    a = np.asarray(fr.convert("RGB"))
    if z > 1.0005:
        M = np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * H / 2]])
        a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)
    return a

def build(spec, timing):
    scenes, events, starts_abs, acc = [], [], [], 0.0
    for i, (sc, tm) in enumerate(zip(spec["scenes"], timing)):
        els = []
        for e in sc["els"]:
            el, t0 = build_el(e, tm["starts"])
            els.append(el)
            snd = e.get("sfx") or ("pop" if e["t"] in ("tag", "quote", "emoji") and t0 > 0.05 else None)
            if snd:
                events.append((snd, acc + t0))
            if e["t"] == "counter":
                events.append(("ding", acc + t0 + 1.4))
        if i > 0:
            events.append(("whoosh", acc - 0.18))
        scenes.append((tm["dur"], els)); starts_abs.append(acc); acc += tm["dur"]
    return scenes, events, starts_abs

def render(spec_path, preview=False):
    spec = json.load(open(spec_path))
    out_dir = os.path.dirname(os.path.abspath(spec_path))
    slug = spec["slug"]
    bg = make_bg(spec.get("brand", "THE DOLLAR X-RAY"))
    voice, timing = tts(spec)
    scenes, events, starts = build(spec, timing)
    if preview:
        ims = []
        for dur, els in scenes:
            ims.append(Image.fromarray(frame(bg, els, dur - 0.05)).resize((270, 480)))
        cols = 4; rows = math.ceil(len(ims) / cols)
        sheet = Image.new("RGB", (270 * cols, 480 * rows), (40, 40, 40))
        for i, im in enumerate(ims):
            sheet.paste(im, ((i % cols) * 270, (i // cols) * 480))
        p = os.path.join(out_dir, f"{slug}_preview.png"); sheet.save(p)
        print("preview", p, "duration", round(sum(d for d, _ in scenes), 2)); return
    import soundfile as sf
    seed = sum(map(ord, slug))
    wav = os.path.join(out_dir, f"{slug}_mix.wav")
    sf.write(wav, mix(voice, events, seed), SR)
    parts = []
    for i, (dur, els) in enumerate(scenes):
        n = int(round(dur * FPS)); tmp = os.path.join(out_dir, f"_s{i}.tmp.mp4"); fin = os.path.join(out_dir, f"_s{i}.mp4")
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                              "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                              "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
        for f in range(n):
            p.stdin.write(frame(bg, els, f / FPS).tobytes())
        p.stdin.close()
        if p.wait() != 0:
            raise SystemExit("scene render failed")
        os.replace(tmp, fin); parts.append(fin)
    lst = os.path.join(out_dir, "_list.txt")
    open(lst, "w").write("".join(f"file '{x}'\n" for x in parts))
    silent = os.path.join(out_dir, "_silent.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", silent], check=True)
    final = os.path.join(out_dir, f"{slug}.mp4"); tmpf = os.path.join(out_dir, "_final.tmp.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", "48000", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", tmpf], check=True)
    os.replace(tmpf, final)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "0.3", "-i", final, "-frames:v", "1",
                    os.path.join(out_dir, f"{slug}_cover.png")], check=True)
    open(os.path.join(out_dir, f"{slug}_caption.txt"), "w").write(spec.get("caption", "").strip() + "\n")
    for x in parts + [lst, silent, wav]:
        os.remove(x)
    print("done", final, round(sum(d for d, _ in scenes), 2), "s")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "setup":
        setup()
    elif cmd == "preview":
        render(sys.argv[2], preview=True)
    elif cmd == "render":
        render(sys.argv[2])
