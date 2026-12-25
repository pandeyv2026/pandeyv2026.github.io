"""Builds index.html from template.html. All pictures are drawn by this script."""
import base64, math, os, random, subprocess, tempfile
import cv2, numpy as np
from PIL import Image
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); TMP = tempfile.mkdtemp(); FONTS = "/tmp/fonts/node_modules/@fontsource-variable/"
b64 = lambda b: base64.b64encode(b if isinstance(b, bytes) else open(b, "rb").read()).decode()
webp = lambda img, q: cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, q])[1].tobytes()
random.seed(4)

def droplet():
    rng = np.random.default_rng(7)
    prof = {
     0: ([0,2.5,4,6,8,10,12,14,16,18,20,21.5,23,25,27,29,31,33],[.02,.02,.03,.04,.07,.11,.145,.175,.21,.235,.255,.26,.25,.20,.125,.05,.01,0]),
     1: ([0,2.5,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32],[.145,.145,.155,.15,.155,.185,.185,.20,.215,.225,.228,.22,.18,.11,.04,.01,0]),
     2: ([0,2.5,4,6,8,9,11,13,15,17,19,21,23,25,27,29,31],[.34,.34,.28,.27,.25,.26,.22,.19,.155,.12,.10,.08,.065,.05,.03,.01,0]),
     3: ([0,2.5,4,6,8,10,12,14,16,18,20,22,24,26,28,31],[.29,.29,.27,.24,.22,.19,.165,.13,.09,.055,.04,.03,.025,.015,.005,0]),
    }
    D, keep = 1.9, 0.225
    r = np.linspace(0, 33, 3301)
    P, S = [], []
    for s, (x, y) in prof.items():
        d = np.interp(r, x, y); w = d*4*np.pi*r**2
        n = int(np.trapezoid(w, r)*keep); c = np.cumsum(w); c /= c[-1]
        rr = np.interp(rng.random(n), c, r); v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
        p = v*rr[:, None]
        if s >= 2: p += np.array([1.8, -1.0, 0.0])*np.exp(-(rr[:, None]/16)**2)
        P.append(p); S.append(np.full(n, s))
    P, S = np.vstack(P), np.concatenate(S)
    u = P/np.maximum(np.linalg.norm(P, axis=1), 1e-6)[:, None]
    bump = .035*np.sin(2.1*u[:, 0]+3*u[:, 1]+.4)+.03*np.sin(3.3*u[:, 2]-2*u[:, 0]+1.1)+.02*np.sin(5*u[:, 1]+4*u[:, 2])
    P *= (1+bump)[:, None]
    for it in range(140):
        pr = cKDTree(P).query_pairs(D, output_type='ndarray')
        d = P[pr[:, 0]]-P[pr[:, 1]]; L = np.linalg.norm(d, axis=1)+1e-9
        f = (d/L[:, None])*((D-L)*.42)[:, None]
        np.add.at(P, pr[:, 0], f); np.add.at(P, pr[:, 1], -f)
    free = 46; v = rng.normal(size=(free, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
    P = np.vstack([P, v*rng.uniform(31.8, 35.2, free)[:, None]]); S = np.concatenate([S, rng.choice([3, 3, 3, 2, 0], free)])
    M = 46.0; q = np.clip(np.round((P+M)/(2*M)*1023), 0, 1023).astype(np.uint32)
    packed = q[:, 0] | q[:, 1] << 10 | q[:, 2] << 20 | S.astype(np.uint32) << 30
    return packed[np.argsort(P[:, 2])].astype('<u4')

def still(data):
    """The droplet cut open, drawn without WebGL. Shown where 3D is not available. Same light as droplet.js."""
    W, H, k = 1800, 1720, 1720/74.4; y, x = -.62, .34
    p = np.stack([(data >> s & 1023)/1023*92-46 for s in (0, 10, 20)], 1); sp = data >> 30
    R = np.array([[math.cos(y), 0, math.sin(y)], [math.sin(x)*math.sin(y), math.cos(x), -math.sin(x)*math.cos(y)], [-math.cos(x)*math.sin(y), math.sin(x), math.cos(x)*math.cos(y)]])
    t = np.clip(p[:, 2]/1.1, 0, 1); s = 1-t*t*(3-2*t); on = s >= .4; p, sp, rad = p[on], sp[on], 1.03*s[on]
    pose = p.copy(); pose[:, 2] += np.maximum(p[:, 2], 0)*1.2; q = pose @ R.T; w = 150/(150-q[:, 2])
    col = np.array([[.47, .51, .55], [.70, .73, .76], [.13, .36, .57], [.45, .65, .82]]); L = np.array([-.45, .62, .66]); L /= np.linalg.norm(L)
    img = np.ones((H, W, 3), np.float32); zb = np.full((H, W), -1e9, np.float32)
    for i in range(len(p)):
        cx, cy, r = W/2+q[i, 0]*w[i]*k, H/2-q[i, 1]*w[i]*k, rad[i]*w[i]*k
        x0, x1, y0, y1 = max(int(cx-r), 0), min(int(cx+r)+2, W), max(int(cy-r), 0), min(int(cy+r)+2, H)
        a, b = np.meshgrid((np.arange(x0, x1)+.5-cx)/r, -(np.arange(y0, y1)+.5-cy)/r); d = a*a+b*b; c = np.sqrt(np.maximum(1-d, 0)); z = q[i, 2]+c*rad[i]
        m = (d < 1) & (z > zb[y0:y1, x0:x1])
        if not m.any(): continue
        n = np.stack([a[m], b[m], c[m]], 1); ps = p[i]+n @ R*rad[i]; s1 = 29.6-np.linalg.norm(ps, axis=1); s2 = .9-ps[:, 2]
        out = np.where((s2 < s1)[:, None], [0, 0, 1], p[i]/np.linalg.norm(p[i])) @ R.T; occ = np.maximum(np.exp(-np.maximum(np.minimum(s1, s2)-.5, 0)*.52), .2)
        if np.linalg.norm(p[i]) > 32: occ = 1
        h = n @ L*.5+.5; mm = out @ L*.5+.5; lit = (.56+.58*h*h)*(.80+.28*mm)*(.72+.28*(n*out).sum(1))*(.5+.5*occ)*(.72+.28*occ)
        img[y0:y1, x0:x1][m] = np.minimum(col[sp[i]]*lit[:, None]*1.22, 1); zb[y0:y1, x0:x1][m] = z[m]
    return webp(cv2.resize((img[:, :, ::-1]*255).astype(np.uint8), (900, 860), interpolation=cv2.INTER_AREA), 72)

def tissue():
    """A slice that looks like an electron microscope picture. Drawn, not real data."""
    subprocess.run(["gcc", "-O2", HERE+"/potts.c", "-o", TMP+"/potts", "-lm"], check=True); subprocess.run([TMP+"/potts", TMP+"/cells", "5"], check=True)
    b = np.fromfile(TMP+'/cells', '<i4'); w, h, n = b[:3]; ty = b[3:3+n]; g = b[3+n:].reshape(h, w)
    DEN, SPI, BOU, AXO, GLI, MYE = range(6)
    rng = np.random.default_rng(5); K = 6; W, H = w*K, h*K
    def noise(scale, amp=1.0):
        r = np.random.default_rng(rng.integers(1 << 30))
        z = r.normal(size=(int(H/scale)+4, int(W/scale)+4)).astype(np.float32)
        z = cv2.resize(cv2.GaussianBlur(z, (0, 0), .8), (W, H), interpolation=cv2.INTER_CUBIC)
        return z/z.std()*amp
    lab = np.zeros((h, w), np.int32); typ = []
    for i in range(n):
        m = (g == i).astype(np.uint8)
        k, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        for c in range(1, k):
            if st[c, 4] >= 45: typ.append(ty[i]); lab[cc == c] = len(typ)
    typ = np.array([-1]+typ)
    best = np.zeros((H, W), np.float32); L = np.zeros((H, W), np.int32)
    for i in range(1, len(typ)):
        ys, xs = np.where(lab == i); y0, y1 = max(ys.min()-5, 0), min(ys.max()+6, h); x0, x1 = max(xs.min()-5, 0), min(xs.max()+6, w)
        m = cv2.resize((lab[y0:y1, x0:x1] == i).astype(np.float32), None, fx=K, fy=K, interpolation=cv2.INTER_LINEAR)
        m = cv2.GaussianBlur(m, (0, 0), 26 if typ[i] == MYE else 9, borderType=cv2.BORDER_REPLICATE)
        B = best[y0*K:y1*K, x0*K:x1*K]; q = m > B; B[q] = m[q]; L[y0*K:y1*K, x0*K:x1*K][q] = i
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    L = cv2.remap(L.astype(np.float32), xx+noise(300, 20)+noise(80, 6.5)+noise(34, 1.6), yy+noise(300, 20)+noise(80, 6.5)+noise(34, 1.6), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE).astype(np.int32)
    for i in range(1, len(typ)):
        k, cc, st, _ = cv2.connectedComponentsWithStats((L == i).astype(np.uint8), connectivity=4)
        if k > 2:
            for c in np.argsort(-st[1:, 4])[1:]+1:
                L[cc == c] = 0
    if (L == 0).any():
        idx = cv2.distanceTransformWithLabels((L == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
        lut = np.zeros(idx.max()+1, np.int32); nz = L > 0; lut[idx[nz]] = L[nz]; L = np.where(nz, L, lut[idx])
    e = np.zeros((H, W), np.uint8); e[:, 1:] |= L[:, 1:] != L[:, :-1]; e[1:] |= L[1:] != L[:-1]
    d = cv2.distanceTransform(1-e, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    base = {DEN: 196, SPI: 186, BOU: 174, AXO: 180, GLI: 206, MYE: 196}
    tone = np.array([0]+[base[t]+rng.normal(0, 6 if t != AXO else 11) for t in typ[1:]], np.float32)
    I = tone[L] + noise(5, 5) + noise(13, 5.5) + noise(38, 4) + noise(420, 5)
    T = typ[L]
    fil = np.abs(noise(16)); I -= np.where(T == DEN, 7, 4)*np.exp(-(fil/.13)**2)
    def patch(cx, cy, R):
        x0, x1, y0, y1 = max(int(cx-R), 0), min(int(cx+R), W), max(int(cy-R), 0), min(int(cy+R), H)
        return slice(y0, y1), slice(x0, x1), xx[y0:y1, x0:x1]-cx, yy[y0:y1, x0:x1]-cy
    occ = np.zeros((H, W), bool)
    ss = lambda a, b_, x: np.clip((x-a)/(b_-a), 0, 1)**2*(3-2*np.clip((x-a)/(b_-a), 0, 1))
    wob1, wob2 = noise(26), noise(60)
    def mito(cx, cy, a, bb, th):
        ys, xs_, X, Y = patch(cx, cy, a+20); X = X+wob2[ys, xs_]*3; Y = Y+wob1[ys, xs_]*1.6
        U, V = X*np.cos(th)+Y*np.sin(th), -X*np.sin(th)+Y*np.cos(th)
        V = V+rng.uniform(-9, 9)*(U/a)**2*1.2+3.5*np.sin(U/a*2.6+cx)
        sd = np.hypot(np.maximum(np.abs(U)-(a-bb), 0), V*(1+.10*np.sin(U/a*2.2+cy)))-bb+wob2[ys, xs_]*2.1+wob1[ys, xs_]*.9
        A = 1-ss(-1, 1.5, sd)
        mat = rng.uniform(112, 132)+wob1[ys, xs_]*6; tilt = rng.uniform(-.5, .5); per = rng.uniform(14.5, 19)
        ph = (U+V*tilt+wob1[ys, xs_]*3.4+wob2[ys, xs_]*7.5)/per; ci = np.floor(ph)
        s = np.abs(np.sin(np.pi*ph)); ext = np.abs(np.sin(ci*12.9898+cx)*43758.5453) % 1; side = np.where(ci % 2 == 0, 1, -1); reach = ss(-5, -12, sd)*ss(-(1.5*ext-.25)*bb-5, -(1.5*ext-.25)*bb+5, side*V)
        c = mat*(1-reach)+reach*(mat-24*np.exp(-((s-.60)/.18)**2)+40*np.exp(-(s/.34)**2))
        c = c-62*np.exp(-((sd+2)/2.2)**2)+20*np.exp(-((sd+6)/1.8)**2)-46*np.exp(-((sd+9.5)/2)**2)
        P = I[ys, xs_]; P[...] = P*(1-A)+c*A; occ[ys, xs_] |= sd < 5
    def ring(cx, cy, r, dark, lumen, wd=2.4, a=1.0, sq=0.0, th=0.0):
        ys, xs_, X, Y = patch(cx, cy, r*1.7+5)
        U, V = X*np.cos(th)+Y*np.sin(th), -X*np.sin(th)+Y*np.cos(th); sd = np.hypot(U*(1-sq), V*(1+sq))-r
        A = (1-ss(-1.2, 1.2, sd-wd*.4))*a; c = lumen+(dark-lumen)*np.exp(-(sd/wd)**2)
        P = I[ys, xs_]; P[...] = P*(1-A)+c*A
    def scatter(mask, k, gap, tries=60):
        pts = []; Y, X = np.where(mask)
        if len(Y) == 0: return pts
        cell = {}
        for _ in range(k*tries):
            j = rng.integers(len(Y)); x, y = X[j], Y[j]; key = (int(x//gap), int(y//gap))
            if any((x-a)**2+(y-b_)**2 < gap*gap for i_ in (-1, 0, 1) for j_ in (-1, 0, 1) for a, b_ in cell.get((key[0]+i_, key[1]+j_), ())): continue
            cell.setdefault(key, []).append((x, y)); pts.append((x, y))
            if len(pts) >= k: break
        return pts
    idx = {t: [i for i in range(1, len(typ)) if typ[i] == t] for t in range(6)}
    area = np.bincount(L.ravel(), minlength=len(typ))
    ds_ = cv2.GaussianBlur(d, (0, 0), 5)
    for i in idx[MYE]:
        m = L == i; q = np.where(ds_[m] > 14, ds_[m], d[m]); I[m] = np.where(q < 40, 96+40*np.sin(2*np.pi*q/6.2+wob2[m]*.5)*(.55+.45*np.clip(wob1[m]+.8, 0, 1)), I[m])
        I[m] -= 70*np.exp(-((q-42)/3.2)**2); occ |= m & (d < 50)
    syn = []
    for i in idx[BOU]:
        ys, xs_ = np.where(cv2.dilate((L == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0); nb = L[ys, xs_]
        c = np.bincount(nb, minlength=len(typ)); c[i] = 0
        cand = [j for j in np.argsort(-c)[:6] if c[j] > 60 and typ[j] in (SPI, DEN)]
        if not cand: continue
        j = sorted(cand, key=lambda q: (typ[q] != SPI, -c[q]))[0]
        q = (nb == j); px, py = xs_[q], ys[q]; k = np.argmin(np.hypot(px-np.median(px), py-np.median(py)))
        if not (90 < px[k] < W-90 and 80 < py[k] < H-80): continue
        seg = np.hypot(px-px[k], py-py[k]) < rng.uniform(62, 88); z = np.ones((H, W), np.uint8); z[py[seg], px[seg]] = 0
        y0, y1, x0, x1 = max(py[k]-170, 0), py[k]+170, max(px[k]-170, 0), px[k]+170
        ds = cv2.distanceTransform(z[y0:y1, x0:x1], cv2.DIST_L2, 5); syn.append((i, j, px[k], py[k], (y0, y1, x0, x1), ds))
    def add_mito(i, k, rmax, amin=34):
        m = (L == i) & ~occ; dd = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        for s_ in syn:
            if s_[0] == i: y0, y1, x0, x1 = s_[4]; dd[y0:y1, x0:x1] = np.where(s_[5] < 78, 0, dd[y0:y1, x0:x1])
        for _ in range(k):
            r = dd.max()
            if r < 26: return
            Y, X = np.where(dd > .86*r); q = rng.integers(len(Y)); bb = min(r*.72, rmax*rng.uniform(.8, 1.05)); cx, cy = X[q], Y[q]
            ths = np.linspace(0, np.pi, 12, endpoint=False); a_best, th_best = bb*1.15, 0
            for th in ths:
                for a in np.arange(bb*1.15, bb*2.9, 5):
                    pts = [(cx+s_*(a-bb)*np.cos(th), cy+s_*(a-bb)*np.sin(th)) for s_ in (-1, 1)]
                    if all(0 <= p < W and 0 <= r_ < H and dd[int(r_), int(p)] > bb+9 for p, r_ in pts):
                        if a > a_best: a_best, th_best = a, th
                    else: break
            if a_best < amin: return
            mito(cx, cy, a_best*rng.uniform(.88, 1), bb, th_best); dd[occ] = 0
            dd = np.minimum(dd, cv2.distanceTransform((~occ & (L == i)).astype(np.uint8), cv2.DIST_L2, 5))
    for i in idx[DEN]: add_mito(i, 3 if area[i] > 160000 else 1, 44)
    for i in idx[BOU]:
        if rng.random() < .8 and area[i] > 30000: add_mito(i, 1, 40)
    for i in idx[MYE]: add_mito(i, 1, 38)
    for i in idx[AXO]:
        if rng.random() < .16: add_mito(i, 1, 30, 26)
    for i in idx[GLI]:
        if area[i] > 26000 and rng.random() < .6: add_mito(i, 1, 30)
    for i in idx[BOU]:
        m = (L == i) & ~occ & (d > 17); pref = noise(120)
        near = np.zeros((H, W), np.float32)
        for s_ in syn:
            if s_[0] == i: y0, y1, x0, x1 = s_[4]; near[y0:y1, x0:x1] = np.exp(-(s_[5]/105)**2)*2.6
        m &= (pref+near) > -.15
        for x, y in scatter(m, int(m.sum()/760), 24): ring(x, y, rng.normal(9.6, .7), 92, 186+rng.normal(0, 7), 2.7, .95, rng.normal(0, .06), rng.uniform(0, 3))
    for i in idx[DEN]+idx[MYE]:
        m = (L == i) & ~occ & (d > (26 if typ[i] == DEN else 58))
        for x, y in scatter(m, int(m.sum()/2600), 33): ring(x, y, 5.2, 116, 188, 2.3, .85)
        for x, y in scatter(cv2.erode(m.astype(np.uint8), np.ones((25, 25))) > 0, int(m.sum()/30000), 85): ring(x, y, rng.uniform(11, 19), 112, 212, 2.6, .9, rng.uniform(.15, .42), rng.uniform(0, 3))
    for i in idx[AXO]:
        m = (L == i) & ~occ & (d > 17)
        for x, y in scatter(m, int(m.sum()/2300*rng.uniform(.3, 1.4)), 26): ring(x, y, 5.0, 118, 178, 2.3, .8)
        if rng.random() < .25:
            for x, y in scatter(m, rng.integers(1, 6), 25): ring(x, y, 9.4, 96, 184, 2.6, .9)
    for i in idx[GLI]:
        m = (L == i) & ~occ & (d > 14) & (noise(110) > .35)
        for x, y in scatter(m, int(m.sum()/420), 15): ring(x, y, 3.0, 104, 96, 2.6, .7)
    for i in idx[SPI]:
        m = (L == i) & ~occ & (d > 24)
        for x, y in scatter(m, rng.integers(1, 3), 60): ring(x, y, rng.uniform(9, 15), 116, 208, 2.6, .9, rng.uniform(.1, .4), rng.uniform(0, 3))
    grain = noise(6)
    for i, j, px, py, (y0, y1, x0, x1), ds in syn:
        s_ = (slice(y0, y1), slice(x0, x1)); l_ = L[s_]; gr = 1+.16*grain[s_]
        P = I[s_]; k = np.where(l_ == j, np.exp(-(np.maximum(ds-3, 0)/19)**2.4)*.93, np.where(l_ == i, .62*np.exp(-(np.maximum(ds-3, 0)/9)**2)*(.55+.45*np.sin(xx[s_]/6.5+yy[s_]/7.7)), 0))
        P[...] = P*(1-k)+(48*gr)*k
    slant = ss(.9, 2.1, noise(150)); wdt = 2.5+4.4*slant; amp = 1-.42*slant
    mem = np.exp(-((d-4.6)/wdt)**2)*amp; gap = np.exp(-(d/2.1)**2)*(1-slant)
    I = I*(1-mem)+58*mem; I = I*(1-gap*.8)+176*gap*.8
    I = cv2.GaussianBlur(I, (0, 0), 1.35)
    O = cv2.resize(I, (W//2, H//2), interpolation=cv2.INTER_AREA)
    nz = cv2.GaussianBlur(rng.normal(size=O.shape).astype(np.float32), (0, 0), .62); nz /= nz.std()
    O = O+nz*6.5; O = (O-O.mean())*1.10+168
    O = np.clip(O, 0, 255).astype(np.uint8)
    l1 = L[::2, ::2]; cells = []
    for i in range(1, len(typ)):
        cs, _ = cv2.findContours((l1 == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs: continue
        c = max(cs, key=cv2.contourArea)
        if cv2.contourArea(c) < 260: continue
        p = cv2.approxPolyDP(c, 1.3, True)[:, 0]; q = np.diff(p, axis=0)
        cells.append(f'<path data-k="{typ[i]}" d="M{p[0][0]} {p[0][1]}l'+' '.join(f'{a} {b_}' for a, b_ in q)+'z"/>')
    return webp(O, 58), ''.join(cells)

def dots(cx, cy, rx, ry, n, cols, flat, keep=()):
    """dots inside a half droplet whose flat side lies on the membrane"""
    pts, out = [], ""
    for _ in range(6000):
        if len(pts) >= n: break
        x, y = random.uniform(-1, 1), random.uniform(.12, .95)
        if x*x + y*y > .74: continue
        p = (cx+x*rx, cy+y*ry*flat)
        if any(math.hypot(p[0]-q[0], p[1]-q[1]) < 9.5 for q in pts) or any(abs(p[0]-a) < 8.5 and p[1] < 293 for a in keep): continue
        pts.append(p); out += f'<circle cx="{p[0]:.0f}" cy="{p[1]:.0f}" r="4" fill="{random.choice(cols)}"/>'
    return out

def vesicle(x, y, r=27):
    s = f'<circle cx="{x}" cy="{y}" r="{r}" fill="#fff" stroke="#59646e" stroke-width="3"/>'
    for i in range(11):
        a, q = random.uniform(0, 6.28), r*.68*math.sqrt(random.random())
        s += f'<circle cx="{x+q*math.cos(a):.0f}" cy="{y+q*math.sin(a):.0f}" r="2.8" fill="#1f262c"/>'
    return s

def bridge(x, c):
    return (f'<g class="{c}"><path d="M{x} 138V196" stroke="#8b96a0" stroke-width="5"/><ellipse cx="{x}" cy="198" rx="10" ry="5.5" fill="#8b96a0"/>'
            f'<ellipse cx="{x}" cy="209" rx="11" ry="6" fill="#0f3557"/><path d="M{x} 209V258" stroke="#0f3557" stroke-width="6"/>'
            f'<path d="M{x} 256c9 5 9 9 0 14s-9 9 0 14" stroke="#0f3557" stroke-width="3.6" fill="none"/><circle class="tip" cx="{x}" cy="290" r="6.2" stroke="#0f3557" stroke-width="3"/></g>')

def receptor(x, cls=""):
    r = "".join(f'<rect class="open" x="{x+d}" y="223" width="9" height="38" rx="4" stroke-width="2"/>' for d in (-10.5, 1.5))
    return f'<g class="{cls}">{r}<path class="flow" d="M{x} 268v20m-6-7 6 8 6-8" stroke="#1f262c" stroke-width="2.6" fill="none"/></g>'

glu = ""
for i in range(36):
    x = max(150, min(350, random.gauss(250, 33))); y = random.uniform(168, 219)
    glu += f'<circle cx="{x:.0f}" cy="{y:.0f}" r="3" fill="#1f262c" style="--o:translate({250-x:.0f}px,{146-y:.0f}px)"/>'
SYN = f'''<svg class="syn" viewBox="0 0 640 392" role="img" aria-labelledby="synT"><title id="synT">Two cells face each other across a gap. Neuroligin-1 holds the receptors opposite the place where signal molecules are released.</title>
<path d="M14 0H626a14 14 0 0 1 14 14V152H0V14A14 14 0 0 1 14 0z" fill="#eceff2"/><path d="M0 248H640V378a14 14 0 0 1-14 14H14a14 14 0 0 1-14-14z" fill="#f2f4f6"/>
<path d="M158 152C150 104 196 80 250 80S350 104 342 152z" fill="#cfd6dc" stroke="#8b96a0" stroke-width="2"/>{dots(250,152,92,70,26,["#59646e","#8b96a0"],-1)}
<path d="M0 152H240M260 152H640M0 162H240M260 162H640" stroke="#a7b1ba" stroke-width="4"/>
<path d="M240 164V145A28 28 0 1 1 260 145V164" fill="#fff" stroke="#59646e" stroke-width="3"/>{"".join(f'<circle cx="{250+x}" cy="{y}" r="2.8" fill="#1f262c"/>' for x,y in ((-13,112),(-4,104),(8,109),(15,121),(-9,125),(3,122),(1,136),(-2,150)))}
{vesicle(424,58)}{vesicle(514,98)}{vesicle(590,46)}
<path d="M0 238H640M0 248H640" stroke="#a7b1ba" stroke-width="4"/>
<g class="glu">{glu}</g>
<g class="low"><path d="M158 250C150 298 196 326 250 326S350 298 342 250z" fill="#d4e3ef" stroke="#1f5a8c" stroke-width="2"/>{dots(250,250,92,74,22,["#1f5a8c","#7fb0d6"],1,(176,196,216,234,266,284,304,324))}{receptor(196)}{receptor(234)}{receptor(266)}{receptor(304,"last")}</g>
{bridge(176,"b1")}{bridge(216,"b2")}{bridge(284,"b3")}{bridge(324,"b4")}
<g class="apart"><path d="M250 300V350" stroke="#59646e" stroke-width="2" stroke-dasharray="5 5"/><path d="M256 350H466M264 343l-9 7 9 7M458 343l9 7-9 7" stroke="#1f262c" stroke-width="2.4" fill="none"/></g>
<text x="18" y="32">Sending cell</text><text x="18" y="376">Receiving cell</text><text x="600" y="207" text-anchor="end">24 nm gap</text><path d="M612 170V230M606 176l6-8 6 8M606 224l6 8 6-8" stroke="#37414a" stroke-width="2" fill="none"/></svg>'''
k = lambda g, t: f'<li><svg viewBox="0 0 24 24" aria-hidden="true">{g}</svg>{t}</li>'
SYNKEY = (k('<circle cx="7" cy="9" r="2.6" fill="#1f262c"/><circle cx="16" cy="7" r="2.6" fill="#1f262c"/><circle cx="12" cy="16" r="2.6" fill="#1f262c"/>', "signal molecules")
        + k('<rect x="4" y="2" width="7" height="20" rx="3" fill="#1f5a8c"/><rect x="13" y="2" width="7" height="20" rx="3" fill="#1f5a8c"/>', "receptor (blue: open)")
        + k('<ellipse cx="12" cy="4" rx="8" ry="3.4" fill="#0f3557"/><path d="M12 4V20" stroke="#0f3557" stroke-width="4"/>', "neuroligin-1")
        + k('<path d="M2 6H22C22 16 17 20 12 20S2 16 2 6z" fill="#d4e3ef" stroke="#1f5a8c" stroke-width="1.8"/>', "protein droplet"))

w = "".join(f'<path d="M60 60L{60+40*math.cos(a):.1f} {60+40*math.sin(a):.1f}" stroke="#8b96a0" stroke-width="2.4"/><circle cx="{60+42*math.cos(a):.1f}" cy="{60+42*math.sin(a):.1f}" r="9" fill="#59646e"/>' for a in [i*math.pi/6 for i in range(12)])
WHEEL = f'<svg viewBox="0 0 120 120" role="img" aria-label="CaMKII drawn as a wheel: a centre with twelve binding sites on short arms">{w}<circle cx="60" cy="60" r="8" fill="#1f262c"/></svg>'

def receptors(n_cluster):
    pts = []
    for i in range(n_cluster):
        r, t = 6.9*math.sqrt(i+.4), i*2.39996
        pts.append((82+r*math.cos(t), 64+r*math.sin(t), 1))
    while len(pts) < 50:
        x, y = random.uniform(9, 151), random.uniform(9, 119)
        if any(math.hypot(x-q[0], y-q[1]) < 14.5 for q in pts): continue
        pts.append((x, y, 0))
    c = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.7" fill="{"#1f5a8c" if s else "#a7b1ba"}"/>' for x, y, s in pts)
    halo = '<circle cx="82" cy="64" r="51" fill="#d4e3ef"/>' if n_cluster else ""
    lab = "37 of 50 dots sit together in one cluster" if n_cluster else "50 dots are spread out with no cluster"
    return f'<svg viewBox="0 0 160 128" role="img" aria-label="{lab}"><rect width="160" height="128" rx="4" fill="#fff"/>{halo}{c}</svg>'

out = "M34 24H604V54H618V100H604V132H34V102H20V56H34z"
st = "".join(f"M{x} 20V136" for x in range(46, 604, 11))
mit = ""
for row, y in enumerate((44, 78, 112)):
    for i in range(9):
        x = 74+i*62+(row % 2)*26
        if x > 586 or (row == 1 and abs(x-319) < 72): continue
        mit += f'<g transform="translate({x} {y})"><rect class="mito" x="-23" y="-8" width="46" height="16" rx="8"/><path d="M-15 3l5-6 5 6 5-6 5 6 5-6 5 6" stroke="#fff" stroke-width="1.8" fill="none" opacity=".75"/></g>'
HEART = f'''<svg class="heart" viewBox="0 0 640 336" role="img" aria-label="A heart muscle cell packed with mitochondria. Below it, a line shows the calcium level rising with every beat."><defs><clipPath id="cc"><path d="{out}"/></clipPath><clipPath id="tr"><rect id="clipr" x="0" y="150" width="640" height="186"/></clipPath></defs>
<path d="{out}" fill="#eceff2"/><g clip-path="url(#cc)"><path d="{st}" stroke="#d3dade" stroke-width="2.4"/><ellipse cx="319" cy="78" rx="46" ry="16" fill="#c3cbd2"/>{mit}</g><path id="glow" d="{out}" fill="#7fb0d6" style="opacity:0;mix-blend-mode:multiply"/><path d="{out}" fill="none" stroke="#8b96a0" stroke-width="3" stroke-linejoin="round"/>
<path d="M34 176V300H612" fill="none" stroke="#a7b1ba" stroke-width="2"/><g clip-path="url(#tr)"><path id="beat"/></g><text x="34" y="165">Calcium</text><text x="612" y="326" text-anchor="end">Time</text></svg>'''

mem = lambda y: f'<path d="M4 {y}H156M4 {y+5}H156" stroke="#a7b1ba" stroke-width="2.4"/>'
rec = lambda x, y: f'<rect x="{x-6}" y="{y}" width="5" height="17" rx="2" fill="#1f5a8c"/><rect x="{x+1}" y="{y}" width="5" height="17" rx="2" fill="#1f5a8c"/>'
pics = [
 '<circle cx="80" cy="53" r="42" fill="#cfd6dc" stroke="#8b96a0" stroke-width="2"/><circle cx="84" cy="52" r="20" fill="#1f5a8c"/>',
 mem(26)+'<path d="M16 32C14 70 34 88 48 88S82 70 80 32z" fill="#cfd6dc" stroke="#8b96a0" stroke-width="2"/><path d="M80 32C78 62 96 76 112 76S146 62 144 32z" fill="#7fb0d6" stroke="#1f5a8c" stroke-width="2"/>',
 mem(40)+'<path d="M34 46C32 80 56 94 80 94S128 80 126 46z" fill="#d4e3ef" stroke="#1f5a8c" stroke-width="2"/>'+"".join(rec(x, 34) for x in (50, 65, 80, 95, 110)),
 mem(38)+mem(62)+'<path d="M38 38C36 10 58 4 80 4S124 10 122 38z" fill="#cfd6dc" stroke="#8b96a0" stroke-width="2"/><path d="M38 68C36 96 58 102 80 102S124 96 122 68z" fill="#d4e3ef" stroke="#1f5a8c" stroke-width="2"/>'+"".join(f'<path d="M{x} 30V52" stroke="#8b96a0" stroke-width="4"/><path d="M{x} 54V80" stroke="#0f3557" stroke-width="4"/>' for x in (56, 104))+rec(80, 57),
 '<rect x="4" y="78" width="152" height="20" rx="10" fill="#e3e8ec" stroke="#8b96a0" stroke-width="2"/>'+"".join(f'<path d="M{x-4} 79V54h8V79" fill="#e3e8ec" stroke="#8b96a0" stroke-width="2"/><circle cx="{x}" cy="43" r="12.5" fill="#1f5a8c"/><path d="M{x-15} 37A15 15 0 0 1 {x+15} 37z" fill="#cfd6dc" stroke="#8b96a0" stroke-width="2"/>' for x in (24, 61, 98, 135)),
]
steps = [("One droplet", "Published, 2025", "Four synapse proteins sort into two layers.", ""),
 ("On a membrane", "Not yet published", "The same proteins under a cell membrane, as in a real synapse.", ""),
 ("Receptors join", "Preprint, 2026", "The droplet gathers receptors into a cluster.", "edge"),
 ("Both sides", "Planned for 2027", "Add the sending side, and the proteins that bridge the gap.", "todo"),
 ("From bond to memory", "Long-term aim", "Work out how much signal is lost when a bond is lost.", "todo")]
ROAD = "".join(f'<li class="{c}"><div class="pic"><svg viewBox="0 0 160 106" aria-hidden="true">{g}</svg></div><div class="mark"></div><h4>{t}</h4><p class="when">{when}</p><p>{d}</p></li>' for g, (t, when, d, c) in zip(pics, steps))

doi = lambda d: "https://doi.org/"+d
groups = [
 ("Synapse", [
  ("Multiphasic protein condensation governed by shape and valency", "V. Pandey, T. Hosokawa, Y. Hayashi, H. Urakubo. Cell Reports 44, 115504 (2025)", doi("10.1016/j.celrep.2025.115504")),
  ("Phase separation of intracellular proteins influences synaptic bistability", "V. Saxena, A. A. Totade, V. Pandey, G. Chauhan. bioRxiv preprint (2026)", doi("10.64898/2026.10.24.761593")),
  ("Shaping condensates at the postsynaptic density", "Invited talk, Japan Neuroscience Society, Niigata, July 2025", "")]),
 ("Brain connectomics", [
  ("Brain connectomics, AI and bio-digital twins", "Invited talks at IISc Bengaluru, IIT Kanpur and IIT (BHU) Varanasi, November 2026", ""),
  ("Circuit modelling of volume electron microscopy derived prefrontal cortico-cortical projections in working memory", "Japan Neuroscience Society Annual Meeting, 2026", ""),
  ("Automated segmentation and proofreading workflows for large-scale electron microscopy datasets", "Invited talk, CBS Forum, RIKEN, 2025", "")]),
 ("Systems biology", [
  ("Mitochondrial depolarization promotes calcium alternans: mechanistic insights from a ventricular myocyte model", "V. Pandey, L.-H. Xie, Z. Qu, Z. Song. PLoS Computational Biology 17, e1008624 (2021)", doi("10.1371/journal.pcbi.1008624")),
  ("Mitochondrial contributions in the genesis of delayed afterdepolarizations in ventricular myocytes", "V. Pandey, L.-H. Xie, Z. Qu, Z. Song. Frontiers in Physiology 12, 744023 (2021)", doi("10.3389/fphys.2021.744023")),
  ("A mathematical tumor growth model for exploring saturated response of M2 macrophages", "K. Dehingia, Y. Alharbi, V. Pandey. Healthcare Analytics 5, 100306 (2024)", "https://doaj.org/article/6e86a7a22c844ea1a70b5b6cad131578"),
  ("From multi-scale to non-local models: comment on “Mathematical models on Alzheimer’s disease and its treatment: a review”", "R. K. Upadhyay, V. Pandey, R. D. Parshad. Physics of Life Reviews 53, 125–127 (2025)", doi("10.1016/j.plrev.2025.02.011")),
  ("A top-down-bottom-up pipeline for the automatic construction of a mechanistic mathematical model of tamoxifen resistance in breast cancer", "Invited talk, MCAIPH-2026, Thapar Institute", "")]),
 ("Code", [
  ("Analysis code and dataset for the Cell Reports paper", "Python. Hosted by co-author Hidetoshi Urakubo", "https://github.com/urakubo/analyses_PIPS_camkii"),
  ("Simulation files and analysis code for the 2026 preprint", "Shared by the authors on GitHub", "https://github.com/SIGNALLING-PAPER/SIGNALLING-PAPER")]),
]
PAPERS = ""
for name, items in groups:
    li = ""
    for t, m, u in items:
        tt = f'<a href="{u}">{t}</a>' if u else t
        li += f'<li><p class="t">{tt}</p><p class="m">{m.replace("V. Pandey", "<strong>V. Pandey</strong>")}</p></li>'
    PAPERS += f'<div class="group"><h3>{name}</h3><ul class="list">{li}</ul></div>'

rows = lambda it: '<dl class="rows">'+"".join(f"<div><dt>{a}</dt><dd>{b}</dd></div>" for a, b in it)+"</dl>"
NEWS = rows([
 ("Dec 2026", "Invited seminars and a mini-course on automated modelling at UNAM, Mexico City, and an online talk for El Colegio Nacional"),
 ("Nov 2026", "Invited talks on brain connectomics, AI and bio-digital twins at three institutes in India"),
 ("Oct 2026", 'New preprint: <a href="https://doi.org/10.64898/2026.10.24.761593">protein droplets gather receptors at the synapse</a>'),
 ("Sep 2026", "Invited talks on bio-digital twins at IIT Bombay and at the Accelerating Biology 2026 symposium, <span class='nb'>C-DAC</span>")])
POSTS = rows([
 ("2025 to now", "Specially Appointed Assistant Professor, <span class='nb'>WPI-PRIMe</span>, The University of Osaka"),
 ("2025 to now", "Visiting Scientist, Fujita Health University"),
 ("2024 to now", "Visiting Scientist, RIKEN, Wako"),
 ("2021 to 2025", "Specially Appointed Researcher, CREST project, National Institutes of Natural Sciences and Fujita Health University"),
 ("2018 to 2020", "Postdoctoral Fellow, University of California, Los Angeles"),
 ("2018", "Postdoctoral Fellow, Ben-Gurion University of the Negev"),
 ("2017", "Research Associate, IIT Bombay")])
EDU = rows([
 ("2010 to 2017", "Integrated MSc and PhD, Indian Institute of Technology Bombay"),
 ("2007 to 2010", "BSc, Dr. RML Avadh University, Ayodhya")])
GRANTS = rows([
 ("2026", "Two LOTUS Programme awards, Japan Science and Technology Agency"),
 ("2026", "Sakura Science Exchange Program grant, Japan Science and Technology Agency"),
 ("2026", "PRIMe Joint Research Grant for Junior Investigator: fatty acid processing in human intestinal organoids"),
 ("2026", "Kishimoto International Travel Award, The University of Osaka"),
 ("2025", "Fujita Health University research grant: dopamine signalling in the cocaine-dependent brain"),
 ("2018", "Kreitman Fellowship, Ben-Gurion University of the Negev"),
 ("2017", "Best Thesis Award, Department of Energy Science and Engineering, IIT Bombay")])

subprocess.run(["pyftsubset", FONTS+"source-sans-3/files/source-sans-3-latin-wght-normal.woff2", "--unicodes=U+0030", "--layout-features=", "--flavor=woff2", "--output-file="+TMP+"/zero"], check=True)
Image.open(HERE+"/../photo.jpg").convert("RGB").crop((158, 2, 668, 512)).resize((280, 280), Image.LANCZOS).save(TMP+"/me.webp", quality=84)
data = droplet(); em, cells = tissue(); T = open(HERE+"/template.html", encoding="utf-8").read()
V = dict(ME=b64(TMP+"/me.webp"), ZERO=b64(TMP+"/zero"), STIX=b64(FONTS+"stix-two-text/files/stix-two-text-latin-wght-normal.woff2"), ATK=b64(FONTS+"atkinson-hyperlegible-next/files/atkinson-hyperlegible-next-latin-wght-normal.woff2"),
 DROPIMG=b64(still(data)), EM=b64(em), DROP=b64(data.tobytes()), DROPJS=open(HERE+"/droplet.js").read(), SYN=SYN, SYNKEY=SYNKEY, WHEEL=WHEEL, DOTS1=receptors(37), DOTS2=receptors(0),
 CELLS=cells, HEART=HEART, ROAD=ROAD, PAPERS=PAPERS, NEWS=NEWS, POSTS=POSTS, EDU=EDU, GRANTS=GRANTS)
for a, b in V.items():
    assert "{{%s}}" % a in T, a
    T = T.replace("{{%s}}" % a, b)
open(HERE+"/../index.html", "w", encoding="utf-8").write(T); print(len(T)//1024, "KB")
