"""
╔══════════════════════════════════════════════════════════════════╗
║        FRUIT NINJA — Palm Tracking Edition                       ║
║  Tracks ONLY your 2 palms using convex hull + shape analysis    ║
║                                                                  ║
║  Install:  pip install opencv-python numpy                       ║
║  Run:      python fruit_ninja_palms.py                           ║
║                                                                  ║
║  Tips:                                                           ║
║   - Show open palms to camera                                    ║
║   - Good lighting, plain background works best                   ║
║   - Calibrate skin tone by pressing C                            ║
║   SPACE — start/pause   R — restart   Q — quit   C — recalibrate║
╚══════════════════════════════════════════════════════════════════╝
"""

import cv2
import numpy as np
import random
import time
import math
import json
import os
from collections import deque

# ══════════════════════════  CONFIG  ═════════════════════════════════════
W, H           = 1280, 720
FPS_TARGET     = 60
LEADERBOARD_F  = "ninja_scores.json"

FRUIT_RADIUS   = 42
BOMB_RADIUS    = 38
SPAWN_INTERVAL = 1.8
SPEED_BASE     = 6.0
SPEED_MAX      = 14.0
COMBO_WINDOW   = 1.2
SLICE_TRAIL    = 18

# Palm detection thresholds
MIN_PALM_AREA      = 4000    # minimum contour area to be a palm
MAX_PALM_AREA      = 80000   # maximum (reject too-large blobs like torso)
MIN_SOLIDITY       = 0.55    # convex hull fill ratio (palm ~0.7, arm ~0.4)
MAX_SOLIDITY       = 0.98    # reject near-perfect circles (face)
MIN_ASPECT         = 0.5     # width/height ratio of bounding rect
MAX_ASPECT         = 2.2
MIN_FINGER_DEFECTS = 1       # at least 1 convexity defect = fingers

# ══════════════════════════  COLOURS  ════════════════════════════════════
BLACK  = (0,   0,   0)
WHITE  = (255, 255, 255)
GREY   = (180, 180, 180)
DGREY  = (60,  60,  60)
RED    = (50,  20,  220)
GREEN  = (50,  200,  50)
YELLOW = (30,  220, 220)
ORANGE = (30,  140, 255)
CYAN   = (220, 200,  30)

FRUIT_DEFS = [
    {"name":"Watermelon","emoji":"W","color":(40,160, 60),"juice":(60, 80,220),"score":1},
    {"name":"Orange",    "emoji":"O","color":(30,140,255),"juice":(40,160,255),"score":1},
    {"name":"Apple",     "emoji":"A","color":(40, 40,220),"juice":(60, 60,240),"score":1},
    {"name":"Mango",     "emoji":"M","color":(20,200,240),"juice":(30,220,255),"score":2},
    {"name":"Pineapple", "emoji":"P","color":(30,200,210),"juice":(40,220,230),"score":2},
    {"name":"Strawberry","emoji":"S","color":(60, 60,210),"juice":(80, 80,240),"score":2},
    {"name":"Banana",    "emoji":"B","color":(30,220,240),"juice":(50,230,255),"score":1},
    {"name":"Grape",     "emoji":"G","color":(180,60,160),"juice":(200,80,180),"score":3},
    {"name":"Kiwi",      "emoji":"K","color":(40,160, 80),"juice":(60,180,100),"score":2},
    {"name":"Lemon",     "emoji":"L","color":(20,220,240),"juice":(30,240,255),"score":1},
]


# ══════════════════════════  HELPERS  ════════════════════════════════════
def dist(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def lerp_color(c1, c2, t):
    return tuple(int(c1[i]+(c2[i]-c1[i])*t) for i in range(3))

def shadow_text(img, text, pos, font, scale, color, thick=2, sh=2):
    x, y = pos
    cv2.putText(img,text,(x+sh,y+sh),font,scale,BLACK,thick+2,cv2.LINE_AA)
    cv2.putText(img,text,(x,y),      font,scale,color,thick,  cv2.LINE_AA)

def load_leaderboard():
    if os.path.exists(LEADERBOARD_F):
        try:
            with open(LEADERBOARD_F) as f: return json.load(f)
        except: pass
    return []

def save_leaderboard(scores):
    scores = sorted(scores, reverse=True)[:10]
    with open(LEADERBOARD_F, "w") as f: json.dump(scores, f)


# ══════════════════════════  PALM DETECTOR  ═══════════════════════════════
class PalmDetector:
    """
    Detects up to 2 palm centres using:
      1. YCrCb skin colour segmentation (auto-calibrated)
      2. Contour filtering by area, solidity, aspect ratio
      3. Convexity defect counting to confirm finger presence
      4. Kalman-style smoothing per palm
    """

    def __init__(self):
        # Skin colour range (YCrCb) — will be refined on calibration
        self.skin_lower = np.array([0,   130,  80], np.uint8)
        self.skin_upper = np.array([255, 175, 130], np.uint8)

        # Morphology kernels
        self._k_open  = np.ones((5,5),  np.uint8)
        self._k_close = np.ones((11,11),np.uint8)
        self._k_dilate= np.ones((7,7),  np.uint8)

        # Smoothed positions for 2 palms
        self._smooth  = [None, None]   # (x,y) smoothed
        self._alpha   = 0.45           # smoothing factor

        # Debug info
        self.debug_mask    = None
        self.debug_contours= []
        self.debug_palms   = []        # list of (cx,cy,area,defects)

        # Calibration state
        self.calibrated = False

    # ── Calibration ───────────────────────────────────────────────────────
    def calibrate_from_roi(self, frame_bgr, roi):
        """
        roi = (x, y, w, h) — region containing skin (e.g. palm held up)
        Samples YCrCb values and updates skin range.
        """
        x, y, w, h = roi
        sample = frame_bgr[y:y+h, x:x+w]
        if sample.size == 0: return
        ycrcb  = cv2.cvtColor(sample, cv2.COLOR_BGR2YCrCb)
        mean   = ycrcb.mean(axis=(0,1))
        std    = ycrcb.std(axis=(0,1))
        margin = np.array([30, 18, 18])
        self.skin_lower = np.clip(mean - std*2 - margin, 0, 255).astype(np.uint8)
        self.skin_upper = np.clip(mean + std*2 + margin, 0, 255).astype(np.uint8)
        self.calibrated = True

    # ── Skin mask ─────────────────────────────────────────────────────────
    def _skin_mask(self, frame_bgr):
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        mask  = cv2.inRange(ycrcb, self.skin_lower, self.skin_upper)
        # Also try HSV for better coverage
        hsv   = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask2 = cv2.inRange(hsv,
                            np.array([0,  25, 50],  np.uint8),
                            np.array([25, 180, 255], np.uint8))
        mask3 = cv2.inRange(hsv,
                            np.array([160, 25, 50],  np.uint8),
                            np.array([180, 180, 255], np.uint8))
        combined = cv2.bitwise_or(mask, cv2.bitwise_or(mask2, mask3))
        # Clean up
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  self._k_open)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, self._k_close)
        combined = cv2.dilate(combined, self._k_dilate)
        return combined

    # ── Convexity defects count ────────────────────────────────────────────
    def _count_finger_defects(self, cnt):
        """Count significant convexity defects (gaps between fingers)."""
        hull = cv2.convexHull(cnt, returnPoints=False)
        if hull is None or len(hull) < 3:
            return 0
        try:
            defects = cv2.convexityDefects(cnt, hull)
        except cv2.error:
            return 0
        if defects is None:
            return 0

        # OpenCV returns defects with shape (N, 1, 4), so flatten it
        # to (N, 4) before checking the fixed-point depth values.
        defects = defects.reshape(-1, 4)
        return int(np.count_nonzero(defects[:, 3] > 10000))

    # ── Is this contour a palm? ───────────────────────────────────────────
    def _is_palm(self, cnt):
        area = cv2.contourArea(cnt)
        if not (MIN_PALM_AREA < area < MAX_PALM_AREA):
            return False, None

        # Solidity = contour area / hull area
        hull_pts = cv2.convexHull(cnt)
        hull_area= cv2.contourArea(hull_pts)
        if hull_area == 0: return False, None
        solidity = area / hull_area
        if not (MIN_SOLIDITY < solidity < MAX_SOLIDITY):
            return False, None

        # Aspect ratio of bounding rect
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / max(h, 1)
        if not (MIN_ASPECT < aspect < MAX_ASPECT):
            return False, None

        # Must have at least some finger defects
        defects = self._count_finger_defects(cnt)
        if defects < MIN_FINGER_DEFECTS:
            return False, None

        # Centroid
        M  = cv2.moments(cnt)
        if M["m00"] == 0: return False, None
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        return True, (cx, cy, area, defects, (x, y, w, h))

    # ── Main detect ───────────────────────────────────────────────────────
    def detect(self, frame_bgr):
        """
        Returns list of up to 2 (x, y) palm centres.
        """
        self.debug_palms    = []
        self.debug_contours = []

        mask = self._skin_mask(frame_bgr)
        self.debug_mask = mask

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for cnt in cnts:
            ok, info = self._is_palm(cnt)
            if ok:
                candidates.append((info, cnt))

        # Sort by area descending — largest 2 = palms
        candidates.sort(key=lambda x: x[0][2], reverse=True)
        top2 = candidates[:2]

        # Sort left-to-right for stable trail assignment
        top2.sort(key=lambda x: x[0][0])

        raw_points = [(info[0], info[1]) for info, _ in top2]
        self.debug_palms    = [info for info, _ in top2]
        self.debug_contours = [cnt  for _, cnt  in top2]

        # Smooth positions
        result = []
        for i in range(2):
            if i < len(raw_points):
                rx, ry = raw_points[i]
                if self._smooth[i] is None:
                    self._smooth[i] = (rx, ry)
                else:
                    sx = int(self._smooth[i][0]*(1-self._alpha) + rx*self._alpha)
                    sy = int(self._smooth[i][1]*(1-self._alpha) + ry*self._alpha)
                    self._smooth[i] = (sx, sy)
                result.append(self._smooth[i])
            else:
                self._smooth[i] = None

        return result

    def draw_debug(self, img, show_mask=False):
        """Draw palm outlines, centres, and debug info."""
        # Draw contours
        colors = [GREEN, CYAN]
        for i, (cnt, info) in enumerate(zip(self.debug_contours,
                                             self.debug_palms)):
            col = colors[i % 2]
            cv2.drawContours(img, [cnt], -1, col, 2, cv2.LINE_AA)
            # Convex hull outline
            hull = cv2.convexHull(cnt)
            cv2.drawContours(img, [hull], -1,
                             lerp_color(col, WHITE, 0.4), 1, cv2.LINE_AA)
            # Centre cross
            cx, cy = info[0], info[1]
            cv2.circle(img, (cx,cy), 18, col,  2, cv2.LINE_AA)
            cv2.circle(img, (cx,cy),  5, col, -1, cv2.LINE_AA)
            cv2.line(img,(cx-22,cy),(cx+22,cy),col,1,cv2.LINE_AA)
            cv2.line(img,(cx,cy-22),(cx,cy+22),col,1,cv2.LINE_AA)
            # Info label
            defects = info[3]
            area    = info[2]
            shadow_text(img, f"P{i+1} def:{defects}",
                        (cx-30, cy-26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)

        # Mini mask preview (top-right corner)
        if show_mask and self.debug_mask is not None:
            mw, mh = 160, 90
            mini   = cv2.resize(self.debug_mask, (mw, mh))
            mini_c = cv2.cvtColor(mini, cv2.COLOR_GRAY2BGR)
            img[8:8+mh, W-mw-8:W-8] = mini_c
            cv2.rectangle(img,(W-mw-8,8),(W-8,8+mh),GREY,1)
            shadow_text(img,"SKIN MASK",(W-mw-4,mh+14),
                        cv2.FONT_HERSHEY_SIMPLEX,0.35,GREY,1)


# ══════════════════════════  GAME OBJECTS  ════════════════════════════════
class Particle:
    def __init__(self, x, y, color, life=0.6):
        self.x,self.y = float(x),float(y)
        self.color = color
        self.vx    = random.uniform(-6,6)
        self.vy    = random.uniform(-8,2)
        self.size  = random.randint(4,10)
        self.life  = life
        self.maxl  = life
        self.grav  = 0.4

    def update(self,dt):
        self.x+=self.vx; self.y+=self.vy
        self.vy+=self.grav; self.life-=dt

    def draw(self,img):
        a=max(0,self.life/self.maxl)
        cv2.circle(img,(int(self.x),int(self.y)),
                   max(1,int(self.size*a)),
                   tuple(int(v*a) for v in self.color),-1,cv2.LINE_AA)

    @property
    def alive(self): return self.life>0


class Fruit:
    def __init__(self,spd=1.0):
        self.fdef    = random.choice(FRUIT_DEFS)
        self.is_bomb = False
        self.sliced  = False
        self.radius  = FRUIT_RADIUS
        self.x = float(random.randint(FRUIT_RADIUS+40,W-FRUIT_RADIUS-40))
        self.y = float(H+FRUIT_RADIUS)
        s = random.uniform(SPEED_BASE,SPEED_BASE+3)*spd
        a = random.uniform(60,120)
        self.vx  = s*math.cos(math.radians(a))*random.choice([-1,1])
        self.vy  = -s*math.sin(math.radians(a))
        self.grav= 0.18
        self.rot = random.uniform(0,360)
        self.rspd= random.uniform(-4,4)

    def update(self,dt):
        self.x+=self.vx; self.y+=self.vy
        self.vy+=self.grav
        self.rot=(self.rot+self.rspd)%360

    def draw(self,img):
        x,y=int(self.x),int(self.y); r=self.radius
        if self.is_bomb:
            cv2.circle(img,(x+3,y+3),r,BLACK,-1,cv2.LINE_AA)
            cv2.circle(img,(x,y),r,(20,20,20),-1,cv2.LINE_AA)
            cv2.circle(img,(x,y),r,(70,70,70),2,cv2.LINE_AA)
            cv2.line(img,(x,y-r),(x+10,y-r-18),(60,130,60),3,cv2.LINE_AA)
            cv2.circle(img,(x+10,y-r-20),5,(30,210,255),-1,cv2.LINE_AA)
            shadow_text(img,"BOMB",(x-24,y+8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.45,WHITE,1)
        else:
            col=self.fdef["color"]
            cv2.circle(img,(x+4,y+4),r,BLACK,-1,cv2.LINE_AA)
            cv2.circle(img,(x,y),r,col,-1,cv2.LINE_AA)
            cv2.circle(img,(x-r//3,y-r//3),r//4,
                       lerp_color(col,WHITE,0.45),-1,cv2.LINE_AA)
            shadow_text(img,self.fdef["emoji"],(x-8,y+8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,WHITE,1)

    def spawn_particles(self):
        c=self.fdef["juice"] if not self.is_bomb else (50,50,50)
        return [Particle(self.x,self.y,c,
                         life=random.uniform(0.4,0.8)) for _ in range(18)]

    @property
    def off_screen(self):
        return self.y>H+60 or self.x<-200 or self.x>W+200


class Bomb(Fruit):
    def __init__(self,spd=1.0):
        super().__init__(spd)
        self.is_bomb=True; self.radius=BOMB_RADIUS
        self.fdef={"juice":(30,30,30),"score":0}


class SliceTrail:
    def __init__(self,maxlen=SLICE_TRAIL):
        self.points=deque(maxlen=maxlen)

    def add(self,pt):
        if pt: self.points.append(pt)

    def draw(self,img,color=WHITE):
        pts=list(self.points)
        if len(pts)<2: return
        for i in range(1,len(pts)):
            a=i/len(pts); th=max(1,int(7*a))
            c=tuple(int(v*a) for v in color)
            cv2.line(img,pts[i-1],pts[i],c,th,cv2.LINE_AA)
            if a>0.7:
                cv2.line(img,pts[i-1],pts[i],
                         (220,240,255),max(1,th-2),cv2.LINE_AA)

    def velocity(self):
        pts=list(self.points)
        if len(pts)<3: return 0
        return sum(dist(pts[-i],pts[-i-1]) for i in range(1,min(5,len(pts))))


# ══════════════════════════  CALIBRATION HELPER  ═════════════════════════
class CalibOverlay:
    """
    Guides user to hold palm in a box for skin tone calibration.
    Press C to trigger, hold palm still for 2 seconds.
    """
    ROI = (W//2-80, H//2-80, 160, 160)   # (x,y,w,h)

    def __init__(self):
        self.active  = False
        self.timer   = 0.0
        self.done    = False
        self.DURATION= 2.0

    def start(self):
        self.active=True; self.timer=0.0; self.done=False

    def update(self,dt):
        if self.active and not self.done:
            self.timer+=dt
            if self.timer>=self.DURATION:
                self.done=True; self.active=False

    def draw(self,img):
        if not self.active: return
        x,y,w,h = self.ROI
        # Animated border
        t   = self.timer/self.DURATION
        col = lerp_color(YELLOW,GREEN,t)
        cv2.rectangle(img,(x,y),(x+w,y+h),col,3)
        # Progress bar
        cv2.rectangle(img,(x,y+h+6),(x+w,y+h+18),DGREY,-1)
        cv2.rectangle(img,(x,y+h+6),(int(x+w*t),y+h+18),col,-1)
        shadow_text(img,"Hold palm here to calibrate",
                    (x-40,y-14),cv2.FONT_HERSHEY_SIMPLEX,0.55,YELLOW,1)

    @property
    def roi(self): return self.ROI


# ══════════════════════════  MAIN GAME  ══════════════════════════════════
class FruitNinja:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        self.cap.set(cv2.CAP_PROP_FPS, FPS_TARGET)

        self.detector  = PalmDetector()
        self.calib_ui  = CalibOverlay()
        self.show_mask = False   # toggle skin mask debug view

        self.leaderboard = load_leaderboard()
        self._reset()

    def _reset(self):
        self.score      = 0
        self.combo      = 0
        self.max_combo  = 0
        self.combo_timer= 0.0
        self.fruits     = []
        self.particles  = []
        self.trails     = [SliceTrail(), SliceTrail()]   # exactly 2 — left + right palm
        self.spawn_timer= 0.0
        self.elapsed    = 0.0
        self.game_over  = False
        self.paused     = False
        self.show_menu  = True
        self.score_anim = []
        self.last_time  = time.time()
        self.bomb_flash = 0.0

    @property
    def speed_mult(self):
        return min(SPEED_MAX/SPEED_BASE, 1.0+self.elapsed/60.0)

    @property
    def spawn_interval(self):
        return max(0.6, SPAWN_INTERVAL-self.elapsed/60.0)

    # ── Collision ─────────────────────────────────────────────────────────
    def _check_slices(self):
        for trail in self.trails:
            pts = list(trail.points)
            if len(pts)<2: continue
            if trail.velocity()<10: continue   # must move fast
            p1,p2 = pts[-2],pts[-1]
            for fruit in self.fruits:
                if fruit.sliced: continue
                if self._line_circle(p1,p2,(int(fruit.x),int(fruit.y)),fruit.radius):
                    fruit.sliced=True
                    self.particles.extend(fruit.spawn_particles())
                    if fruit.is_bomb:
                        self.bomb_flash=1.0; self.game_over=True
                        self._anim("BOMB!",int(fruit.x),int(fruit.y),(30,30,220))
                    else:
                        self.combo+=1; self.combo_timer=COMBO_WINDOW
                        mult=max(1,self.combo//3)
                        total=fruit.fdef["score"]*mult
                        self.score+=total
                        self.max_combo=max(self.max_combo,self.combo)
                        lbl=f"+{total}"+(f"  x{mult} COMBO!" if mult>1 else "")
                        self._anim(lbl,int(fruit.x),int(fruit.y),
                                   YELLOW if mult>1 else WHITE)

    def _line_circle(self,p1,p2,c,r):
        dx,dy=p2[0]-p1[0],p2[1]-p1[1]
        fx,fy=p1[0]-c[0], p1[1]-c[1]
        a=dx*dx+dy*dy
        if a==0: return dist(p1,c)<=r
        b=2*(fx*dx+fy*dy); c2=fx*fx+fy*fy-r*r
        disc=b*b-4*a*c2
        if disc<0: return False
        disc=math.sqrt(disc)
        t1=(-b-disc)/(2*a); t2=(-b+disc)/(2*a)
        return (0<=t1<=1) or (0<=t2<=1)

    def _anim(self,txt,x,y,col):
        self.score_anim.append([txt,x,y,1.2,col])

    # ── Draw HUD ──────────────────────────────────────────────────────────
    def _draw_hud(self,img,palms_found):
        shadow_text(img,f"SCORE  {self.score:05d}",
                    (20,50),cv2.FONT_HERSHEY_SIMPLEX,1.1,WHITE,2)
        if self.combo>=3:
            col=YELLOW if self.combo<6 else (30,80,255)
            shadow_text(img,f"COMBO  x{self.combo}",
                        (20,90),cv2.FONT_HERSHEY_SIMPLEX,0.8,col,2)
        lv=int(1+self.elapsed/20)
        shadow_text(img,f"LVL {lv}",
                    (W-130,50),cv2.FONT_HERSHEY_SIMPLEX,0.9,GREY,2)
        shadow_text(img,f"{int(self.elapsed)}s",
                    (W-120,88),cv2.FONT_HERSHEY_SIMPLEX,0.75,GREY,2)
        top=max(self.leaderboard) if self.leaderboard else 0
        shadow_text(img,f"BEST  {top:05d}",
                    (W//2-90,50),cv2.FONT_HERSHEY_SIMPLEX,0.85,GREY,2)

        # Palm detection indicator
        pal_col = GREEN if palms_found==2 else (YELLOW if palms_found==1 else (50,50,180))
        shadow_text(img,f"PALMS: {palms_found}/2",
                    (20,H-20),cv2.FONT_HERSHEY_SIMPLEX,0.55,pal_col,1)
        shadow_text(img,"C=calibrate  M=mask  SPACE=pause  Q=quit",
                    (W//2-260,H-20),cv2.FONT_HERSHEY_SIMPLEX,0.45,DGREY,1)

        for anim in self.score_anim:
            txt,x,y,t,col=anim
            yoff=int((1.2-t)*60)
            shadow_text(img,txt,(x-40,y-yoff),
                        cv2.FONT_HERSHEY_SIMPLEX,0.8,col,2)
            anim[3]-=0.04
        self.score_anim=[a for a in self.score_anim if a[3]>0]

        if self.paused:
            ov=img.copy()
            cv2.rectangle(ov,(0,0),(W,H),BLACK,-1)
            cv2.addWeighted(ov,0.5,img,0.5,0,img)
            shadow_text(img,"PAUSED",(W//2-90,H//2),
                        cv2.FONT_HERSHEY_DUPLEX,2.0,WHITE,3)

    def _draw_menu(self,img):
        ov=img.copy()
        cv2.rectangle(ov,(0,0),(W,H),BLACK,-1)
        cv2.addWeighted(ov,0.65,img,0.35,0,img)
        shadow_text(img,"FRUIT NINJA",(W//2-200,H//2-130),
                    cv2.FONT_HERSHEY_DUPLEX,2.2,WHITE,3)
        shadow_text(img,"PALM TRACKING EDITION",(W//2-195,H//2-80),
                    cv2.FONT_HERSHEY_SIMPLEX,1.0,GREY,2)
        lines=[
            "Show OPEN PALMS to the camera",
            "Move palms FAST to slice fruits",
            "BOMB = instant game over",
            "Chain slices for COMBO multiplier",
            "",
            "C — calibrate skin tone first!",
            "SPACE — start     Q — quit",
        ]
        for i,line in enumerate(lines):
            col = YELLOW if "calibrate" in line else GREY
            shadow_text(img,line,(W//2-240,H//2+10+i*34),
                        cv2.FONT_HERSHEY_SIMPLEX,0.65,col,1)
        if self.leaderboard:
            shadow_text(img,"TOP SCORES",(W-240,H//2-100),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,YELLOW,2)
            for i,sc in enumerate(sorted(self.leaderboard,reverse=True)[:5]):
                shadow_text(img,f"#{i+1}  {sc:05d}",
                            (W-220,H//2-60+i*34),
                            cv2.FONT_HERSHEY_SIMPLEX,0.65,WHITE,1)

    def _draw_game_over(self,img):
        ov=img.copy()
        cv2.rectangle(ov,(0,0),(W,H),(0,0,40),-1)
        cv2.addWeighted(ov,0.7,img,0.3,0,img)
        shadow_text(img,"GAME OVER",(W//2-180,H//2-120),
                    cv2.FONT_HERSHEY_DUPLEX,2.2,(30,30,220),3)
        shadow_text(img,f"SCORE:  {self.score:05d}",
                    (W//2-140,H//2-50),cv2.FONT_HERSHEY_SIMPLEX,1.2,WHITE,2)
        shadow_text(img,f"BEST COMBO:  x{self.max_combo}",
                    (W//2-160,H//2),cv2.FONT_HERSHEY_SIMPLEX,0.9,GREY,2)
        top=max(self.leaderboard) if self.leaderboard else 0
        if self.score>top:
            shadow_text(img,"NEW HIGH SCORE!",
                        (W//2-190,H//2+50),cv2.FONT_HERSHEY_SIMPLEX,1.0,YELLOW,2)
        shadow_text(img,"R — play again     Q — quit",
                    (W//2-210,H//2+110),cv2.FONT_HERSHEY_SIMPLEX,0.75,GREY,2)
        shadow_text(img,"LEADERBOARD",(W-260,H//2-100),
                    cv2.FONT_HERSHEY_SIMPLEX,0.75,YELLOW,2)
        for i,sc in enumerate(sorted(self.leaderboard,reverse=True)[:5]):
            shadow_text(img,f"#{i+1}  {sc:05d}",
                        (W-240,H//2-60+i*34),cv2.FONT_HERSHEY_SIMPLEX,0.7,
                        YELLOW if sc==self.score else WHITE,1)

    # ── Main loop ─────────────────────────────────────────────────────────
    def run(self):
        cv2.namedWindow("Fruit Ninja", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Fruit Ninja", W, H)

        while True:
            ret, frame = self.cap.read()
            if not ret: break
            frame    = cv2.resize(frame,(W,H))
            frame    = cv2.flip(frame,1)
            game_img = frame.copy()
            ov       = np.zeros_like(frame)
            cv2.addWeighted(ov,0.35,game_img,0.65,0,game_img)

            now = time.time()
            dt  = min(now-self.last_time,0.05)
            self.last_time=now

            # ── Calibration UI ────────────────────────────────────────────
            self.calib_ui.update(dt)
            self.calib_ui.draw(game_img)
            if self.calib_ui.done:
                x,y,w,h=self.calib_ui.roi
                self.detector.calibrate_from_roi(frame,(x,y,w,h))
                self.calib_ui.done=False
                # Show confirmation
                shadow_text(game_img,"Skin calibrated!",(W//2-100,H//2+110),
                            cv2.FONT_HERSHEY_SIMPLEX,0.75,GREEN,2)

            # ── Palm detection ────────────────────────────────────────────
            palms = self.detector.detect(frame)

            # Draw palm debug overlay
            self.detector.draw_debug(game_img, show_mask=self.show_mask)

            # Update trails (strictly 2)
            trail_colors = [GREEN, CYAN]
            for i in range(2):
                pt = palms[i] if i < len(palms) else None
                self.trails[i].add(pt)
                self.trails[i].draw(game_img, trail_colors[i])

            # ── Menu ──────────────────────────────────────────────────────
            if self.show_menu:
                self._draw_menu(game_img)

            elif self.game_over:
                for p in self.particles: p.draw(game_img)
                if self.bomb_flash>0:
                    bf=np.full_like(game_img,(0,0,200),dtype=np.uint8)
                    cv2.addWeighted(bf,self.bomb_flash*0.6,game_img,
                                    1-self.bomb_flash*0.6,0,game_img)
                    self.bomb_flash=max(0,self.bomb_flash-0.08)
                self._draw_game_over(game_img)

            elif not self.paused:
                self.elapsed    +=dt
                self.spawn_timer+=dt
                self.combo_timer-=dt
                if self.combo_timer<=0: self.combo=0

                if self.spawn_timer>=self.spawn_interval:
                    self.spawn_timer=0
                    bc=min(0.2,0.02+self.elapsed/300)
                    if random.random()<bc:
                        self.fruits.append(Bomb(self.speed_mult))
                    else:
                        for _ in range(random.randint(1,min(3,1+int(self.elapsed/20)))):
                            self.fruits.append(Fruit(self.speed_mult))

                for f in self.fruits: f.update(dt)
                self.fruits=[f for f in self.fruits if not f.sliced and not f.off_screen]
                for p in self.particles: p.update(dt)
                self.particles=[p for p in self.particles if p.alive]

                if palms: self._check_slices()

                for f in self.fruits:  f.draw(game_img)
                for p in self.particles: p.draw(game_img)
                self._draw_hud(game_img, len(palms))

            else:
                for f in self.fruits: f.draw(game_img)
                self._draw_hud(game_img, len(palms))

            cv2.imshow("Fruit Ninja", game_img)
            key=cv2.waitKey(1)&0xFF

            if key==ord('q') or key==27:
                break
            elif key==ord(' '):
                if self.show_menu: self.show_menu=False
                elif not self.game_over: self.paused=not self.paused
            elif key==ord('r'):
                if self.game_over or self.show_menu:
                    if self.score>0:
                        self.leaderboard.append(self.score)
                        save_leaderboard(self.leaderboard)
                    self._reset(); self.show_menu=False
            elif key==ord('c') or key==ord('C'):
                self.calib_ui.start()
            elif key==ord('m') or key==ord('M'):
                self.show_mask=not self.show_mask

            if self.game_over and self.score>0:
                if self.score not in self.leaderboard:
                    self.leaderboard.append(self.score)
                    save_leaderboard(self.leaderboard)

        self.cap.release()
        cv2.destroyAllWindows()


# ══════════════════════════  ENTRY  ══════════════════════════════════════
if __name__ == "__main__":
    print("╔══════════════════════════════════════════╗")
    print("║   FRUIT NINJA — Palm Tracking Edition    ║")
    print("╠══════════════════════════════════════════╣")
    print("║  pip install opencv-python numpy         ║")
    print("╠══════════════════════════════════════════╣")
    print("║  C     — calibrate skin tone             ║")
    print("║  M     — toggle skin mask view           ║")
    print("║  SPACE — start / pause                   ║")
    print("║  R     — restart                         ║")
    print("║  Q     — quit                            ║")
    print("╚══════════════════════════════════════════╝\n")
    FruitNinja().run()