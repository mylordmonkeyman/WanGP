"""Experimental stable spatial crop for MSR; YUV420P, no resizing."""
import math

import numpy as np


def validate_box(box, width, height):
    if len(box) != 4 or any(type(v) is not int or v % 32 for v in box):
        raise ValueError("MSR ROI must be x,y,width,height, all multiples of 32")
    x, y, w, h = box
    # WanGP floors the canvas to vae_block_size=64 before resizing anchors.
    # LTX's non-alpha generation also rounds model dimensions to 64.
    if w % 64 or h % 64:
        raise ValueError("MSR ROI width and height must be multiples of 64 for WanGP LTX")
    if (x < 0 or y < 0 or w < 384 or h < 256
            or x+w > width or y+h > height or w*h > .60*width*height):
        raise ValueError("MSR ROI outside bounds, too small, or exceeds 60% of source area")
    return tuple(box)


def _planes(frames, w, h):
    if (frames.ndim != 2 or frames.dtype != np.uint8 or w % 2 or h % 2
            or frames.shape[1] != w*h*3//2):
        raise ValueError("Unexpected packed YUV420P frame geometry")
    n = len(frames)
    k = w*h
    return (frames[:, :k].reshape(n, h, w),
            frames[:, k:k+k//4].reshape(n, h//2, w//2),
            frames[:, k+k//4:].reshape(n, h//2, w//2))


def crop_frames(frames, width, height, box):
    x, y, w, h = validate_box(box, width, height)
    result = []
    for p, s in zip(_planes(frames, width, height), (1, 2, 2)):
        result.append(p[:, y//s:(y+h)//s, x//s:(x+w)//s].reshape(len(frames), -1))
    return np.concatenate(result, axis=1)


def _axis_alpha(length, feather, low_edge, high_edge):
    a = np.ones(length, np.float32)
    ramp = (1-np.cos(np.linspace(0, np.pi, feather+1, dtype=np.float32)))/2
    if not low_edge:
        a[:feather] = ramp[:-1]
    if not high_edge:
        a[-feather:] = ramp[-2::-1]
    return a


def compose_roi(original, refined, width, height, box, feather=64):
    x, y, w, h = validate_box(box, width, height)
    if type(feather) is not int or feather < 2 or feather % 2 or feather*2 >= min(w,h):
        raise ValueError("Invalid MSR ROI feather width")
    if len(original) != len(refined):
        raise ValueError("MSR ROI frame count mismatch")
    out = original.copy()
    for p, q, s in zip(_planes(out, width, height), _planes(refined, w, h), (1,2,2)):
        ax = _axis_alpha(w//s, feather//s, x == 0, x+w == width)
        ay = _axis_alpha(h//s, feather//s, y == 0, y+h == height)
        alpha = ay[:, None] * ax[None, :]
        region = p[:, y//s:(y+h)//s, x//s:(x+w)//s]
        # Frame-wise to bound scratch allocation; untouched pixels never converted.
        for i in range(len(region)):
            region[i] = np.rint(region[i]*(1-alpha)+q[i]*alpha).astype(np.uint8)
    return out


def stable_box(boxes, width, height, margin=64):
    """One aligned crop enclosing the detected trajectory plus spare context."""
    if not boxes:
        return None
    l = min(x for x,y,w,h in boxes)-margin
    t = min(y for x,y,w,h in boxes)-margin
    r = max(x+w for x,y,w,h in boxes)+margin
    b = max(y+h for x,y,w,h in boxes)+margin
    def axis(lo, hi, limit, minimum):
        lo = max(0, (lo//32)*32)
        hi = min(limit, math.ceil(hi/32)*32)
        size = max(minimum, math.ceil((hi-lo)/64)*64)
        start = max(0, min(limit-size, ((lo+hi-size)//64)*32))
        if start+size < hi:
            start = hi-size
        return start, size
    x, w = axis(l,r,width,384)
    y, h = axis(t,b,height,256)
    try:
        return validate_box((x,y,w,h),width,height)
    except ValueError:
        return None


def auto_box(frames, width, height):
    """Conservative optional CPU detector. Uncertain tracks fall back to full frame."""
    try:
        import cv2
    except ImportError:
        return None, "opencv unavailable"
    from pathlib import Path
    root = Path(cv2.data.haarcascades)
    frontal = cv2.CascadeClassifier(str(root/"haarcascade_frontalface_default.xml"))
    profile = cv2.CascadeClassifier(str(root/"haarcascade_profileface.xml"))
    if frontal.empty() or profile.empty():
        return None, "local face cascades unavailable"
    luma = _planes(frames,width,height)[0]
    sample = sorted(set(range(0,len(luma),4)) | {len(luma)-1})
    boxes, seen = [], []
    for i in sample:
        gray = np.ascontiguousarray(luma[i])
        def detect(cascade, img):
            return cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5, minSize=(36,36))
        found = [tuple(map(int,b)) for b in detect(frontal,gray)]
        found += [tuple(map(int,b)) for b in detect(profile,gray)]
        found += [(width-int(x)-int(w),int(y),int(w),int(h))
                  for x,y,w,h in detect(profile,np.ascontiguousarray(gray[:,::-1]))]
        if not found:
            continue
        # Reject jumps to different subjects; conservative fallback on missing coverage.
        if boxes:
            px,py,pw,ph=boxes[-1]
            found=[b for b in found if abs(b[0]+b[2]/2-px-pw/2)<=128
                   and abs(b[1]+b[3]/2-py-ph/2)<=96
                   and .4*pw <= b[2] <= 2.5*pw]
        if not found:
            continue
        boxes.append(max(found,key=lambda b:b[2]*b[3]))
        seen.append(i)
    if (len(seen)<.7*len(sample) or seen[0]>8 or seen[-1]<len(luma)-9
            or any(b-a>16 for a,b in zip(seen,seen[1:]))):
        return None, "insufficient continuous face detections"
    box = stable_box(boxes,width,height)
    return box, "stable sampled face envelope" if box else "face envelope exceeds crop bounds"


def select_box(request, frames, width, height):
    if request == "auto":
        return auto_box(frames,width,height)
    try:
        box = tuple(int(v) for v in request.split(","))
    except ValueError as exc:
        raise ValueError("MSR ROI requires auto or x,y,width,height") from exc
    return validate_box(box,width,height), "manual stable crop"
