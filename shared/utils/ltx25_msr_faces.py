"""Conservative, opt-in face routing for the bounded LTX 2.5 MSR chain.

Uses local OpenCV 4.x Haar classifiers only. Weak or missing evidence is not
a guarantee of no faces; human-focused prompts veto the skip path.
"""
import math
import re
import time
from pathlib import Path

import numpy as np

from shared.utils.ltx25_msr_roi import _planes, stable_box

POLICY = "face_route_v1"
HUMAN_WORDS = re.compile(
    r"\b(?:person|people|humans?|wom[ae]n|m[ae]n|girls?|boys?|child(?:ren)?|"
    r"bab(?:y|ies)|teens?|teenagers?|adults?|faces?|portraits?|couples?|"
    r"famil(?:y|ies)|crowds?|audiences?|pedestrians?|actors?|actresses|"
    r"performers?|dancers?|singers?|workers?|customers?|vendors?|"
    r"models?|friends?|brides?|grooms?|soldiers?|drivers?|riders?|"
    r"athletes?|doctors?|nurses?|students?|teachers?|interviews?|"
    r"characters?|selfies|selfie|smil(?:e|es|ing)|speaking|talking|"
    r"he|she|her|his|him|they|their|them)\b", re.IGNORECASE)


def _center(b):
    x,y,w,h=b
    return x+w/2,y+h/2


def _distance(a,b):
    x,y=_center(a)
    u,v=_center(b)
    return math.hypot(x-u,y-v)


def _match(a,b,limit=100):
    return (_distance(a,b)<=limit and .45*a[2]<=b[2]<=2.2*a[2]
            and .45*a[3]<=b[3]<=2.2*a[3])


def _strong(d):
    box,kind,score=d
    return score >= (5.0 if kind=="frontal" else 3.0)


def _rank(d,prev=None):
    box,kind,score=d
    val=min(8.,score)+(0.4 if kind=="frontal" else 0)
    if prev is not None:
        val-=.045*_distance(prev,box)+3*abs(math.log(box[2]/prev[2]))
    else:
        val+=.008*min(box[2],160)
    return val


def _inside(b,crop,width,height):
    x,y,w,h=crop
    a,b0,bw,bh=b
    # Keep important faces out of the feather ramp unless at a source edge.
    return (a>=x+(0 if x==0 else 48) and b0>=y+(0 if y==0 else 48)
            and a+bw<=x+w-(0 if x+w==width else 48)
            and b0+bh<=y+h-(0 if y+h==height else 48))


def decide_route(observations, frame_count, width, height, prompt, allow_skip=False):
    """Pure policy over sampled frames. Detections: (box, kind, score)."""
    human_prompt=bool(HUMAN_WORDS.search(prompt or ""))
    observed=[(i,[d for d in ds if d[2]>=0]) for i,ds in observations]
    count=sum(len(ds) for _,ds in observed)
    strong=sum(_strong(d) for _,ds in observed for d in ds)
    repeated=any(0<j-i<=12 and _match(a[0],b[0],80)
                 for k,(i,ds) in enumerate(observed) for j,es in observed[k+1:k+3]
                 for a in ds for b in es)
    result=dict(policy=POLICY, route="full", box=None, sample_frames=len(observed),
                candidate_count=count, strong_count=strong,
                repeated_evidence=bool(repeated), human_prompt=human_prompt,
                tracked_frames=0)
    # Fail closed if caller supplied partial/missing scan results.
    indices=[i for i,_ in observed]
    if (not indices or indices[0]!=0 or indices[-1]!=frame_count-1
            or any(not 0<b-a<=6 for a,b in zip(indices,indices[1:]))):
        return dict(result,reason="incomplete face scan")
    if not strong and not repeated:
        if allow_skip and prompt and not human_prompt:
            return dict(result,route="skip",reason="no strong or recurring face evidence; no human prompt cue")
        return dict(result,reason="no credible face track; skip disabled or prompt may contain people")
    track=[]
    for i,ds in observed:
        prev=track[-1][1][0] if track else None
        candidates=ds if prev is None else [d for d in ds if _match(prev,d[0],100)]
        if candidates:
            track.append((i,max(candidates,key=lambda d:_rank(d,prev))))
    result["tracked_frames"]=len(track)
    if (len(track)<.70*len(observed) or track[0][0]>8 or track[-1][0]<frame_count-9
            or any(b[0]-a[0]>18 for a,b in zip(track,track[1:]))):
        return dict(result,reason="face evidence but intermittent or ambiguous primary track")
    boxes=[d[0] for _,d in track]
    box=stable_box(boxes,width,height,margin=64)
    if not box or not all(_inside(b,box,width,height) for b in boxes):
        return dict(result,reason="face track cannot fit safely inside a bounded crop")
    # Don't ignore other prominent, credible faces outside the safe crop.
    track_by_frame=dict(track)
    typical=float(np.median([b[2] for b in boxes]))
    for i,ds in observed:
        primary=track_by_frame.get(i)
        for d in ds:
            b=d[0]
            if (_strong(d) and b[2]>=.55*typical
                    and (primary is None or not _match(primary[0],b,55))
                    and not _inside(b,box,width,height)):
                return dict(result,reason="another prominent face may lie outside the crop")
    return dict(result,route="roi",box=box,reason="stable primary face track within safe crop")


def scan_faces(frames,width,height,prompt,allow_skip=False):
    """Scan at 6-frame intervals on CPU, then decide. Never download weights."""
    start=time.monotonic()
    try:
        import cv2
        root=Path(cv2.data.haarcascades)
        frontal=cv2.CascadeClassifier(str(root/"haarcascade_frontalface_default.xml"))
        profile=cv2.CascadeClassifier(str(root/"haarcascade_profileface.xml"))
        if frontal.empty() or profile.empty():
            raise RuntimeError("local classifiers missing")
        luma=_planes(frames,width,height)[0]
        sw,sh=round(width*.75),round(height*.75)
        old_threads=cv2.getNumThreads()
        cv2.setNumThreads(min(2,max(1,old_threads)))
        try:
            observations=[]
            for i in sorted(set(range(0,len(luma),6))|{len(luma)-1}):
                gray=cv2.resize(luma[i],(sw,sh),interpolation=cv2.INTER_AREA)
                candidates=[]
                for kind,cas,img in (("frontal",frontal,gray),("profile",profile,gray),
                                     ("mirror",profile,np.ascontiguousarray(gray[:,::-1]))):
                    boxes,_,weights=cas.detectMultiScale3(
                        img,scaleFactor=1.12,minNeighbors=3,minSize=(24,24),
                        outputRejectLevels=True)
                    for (x,y,w,h),score in zip(boxes,weights):
                        if kind=="mirror":
                            x=sw-x-w
                        box=(round(x*width/sw),round(y*height/sh),
                             round(w*width/sw),round(h*height/sh))
                        candidates.append((box,kind,float(score)))
                observations.append((i,candidates))
        finally:
            cv2.setNumThreads(old_threads)
        result=decide_route(observations,len(luma),width,height,prompt,allow_skip)
        result["opencv"]=cv2.__version__
    except Exception as exc:
        # It is safer to refine than silently skip when the detector is unavailable.
        result=dict(policy=POLICY,route="full",box=None,reason=f"detector unavailable: {type(exc).__name__}: {exc}")
    result["scan_seconds"]=time.monotonic()-start
    return result


def scan_source_faces(source,frames,width,height,prompt,allow_skip=False):
    """Optional isolated OpenCV worker; never alter the parent import environment.

    A separate package target supports WanGP installs with OpenCV 5, where
    Haar classifiers are no longer exposed. Only this child sees the target.
    """
    import json
    import os
    import subprocess
    import sys

    target=os.environ.get("WAN2GP_LTX25_MSR_FACE_PYTHONPATH")
    if not target:
        return scan_faces(frames,width,height,prompt,allow_skip)
    start=time.monotonic()
    try:
        target=Path(target).resolve(strict=True)
        if not target.is_dir():
            raise ValueError("face detector package target is not a directory")
        env=dict(os.environ)
        env["PYTHONPATH"]=str(target)+(os.pathsep+env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        args=[sys.executable,"-m","scripts.ltx25_msr_face_probe","--video",
              str(Path(source).resolve(strict=True)),"--prompt="+(prompt or "")]
        if not allow_skip:
            args.append("--no-skip")
        p=subprocess.run(args,env=env,capture_output=True,text=True,check=True,timeout=90)
        result=json.loads(p.stdout)
        if (not isinstance(result,dict) or result.get("policy")!=POLICY
                or result.get("route") not in ("roi","full","skip")
                or (result["route"]=="skip" and (not allow_skip or not prompt or HUMAN_WORDS.search(prompt)))
                or not isinstance(result.get("reason"),str)):
            raise ValueError("invalid isolated face worker decision")
        if result["route"]=="roi":
            from shared.utils.ltx25_msr_roi import validate_box
            result["box"]=validate_box(result["box"],width,height)
        elif result.get("box") is not None:
            raise ValueError("unexpected isolated worker crop")
        result["isolated_worker"]=True
    except Exception as exc:
        result=dict(policy=POLICY,route="full",box=None,isolated_worker=True,
                    reason=f"isolated face detector failed: {type(exc).__name__}: {exc}")
    result["worker_wall_seconds"]=time.monotonic()-start
    return result
