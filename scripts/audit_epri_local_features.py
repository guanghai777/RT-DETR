#!/usr/bin/env python3
"""Supplement EPRI perceptual hashes with SIFT retrieval and RANSAC verification.

Read-only; no detector, model training, or label changes. Requires OpenCV.
"""
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/dataset-audit/EPRI_v11_mirror4_2026-12-06'
cv2.setNumThreads(1)
cv2.setRNGSeed(20261206)


def main():
    rec=[r for r in json.loads((OUT/'inventory.json').read_text()) if '__mirror_' not in r['image']]
    def extract(r):
        im=cv2.imread(str(ROOT/r['image_path']),cv2.IMREAD_REDUCED_GRAYSCALE_4)
        h,w=im.shape
        im=cv2.resize(im,(round(w*min(1,640/max(w,h))),round(h*min(1,640/max(w,h)))))
        kp,de=cv2.SIFT_create(nfeatures=500).detectAndCompute(im,None)
        return np.array([k.pt for k in kp],dtype=np.float32),de
    with ThreadPoolExecutor(max_workers=4) as pool:
        feats=list(pool.map(extract,rec))
    des=np.concatenate([f[1] for f in feats]); owners=np.concatenate([np.full(len(f[1]),i) for i,f in enumerate(feats)])
    flann=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=64))
    flann.add([des]);flann.train()
    candidates=set();votes={}
    for i,(_,de) in enumerate(feats):
        count=Counter()
        for nn in flann.knnMatch(de,k=10):
            other=[m for m in nn if owners[m.trainIdx]!=i]
            if len(other)>1 and other[0].distance < .72*other[1].distance:
                count[int(owners[other[0].trainIdx])]+=1
        for j,n in count.items():
            if n>=8:
                key=tuple(sorted((i,j)));candidates.add(key);votes[key]=max(n,votes.get(key,0))
        if i%100==0: print('SIFT retrieval',i,len(rec),flush=True)
    rows=[]
    bf=cv2.BFMatcher()
    for i,j in sorted(candidates):
        pa,da=feats[i];pb,db=feats[j]
        good=[m for m,n in bf.knnMatch(da,db,k=2) if m.distance<.72*n.distance]
        if len(good)<8:continue
        a=np.float32([pa[m.queryIdx] for m in good]);b=np.float32([pb[m.trainIdx] for m in good])
        H,mask=cv2.findHomography(a,b,cv2.RANSAC,3.0)
        n=int(mask.sum()) if mask is not None else 0
        if n<8:continue
        hull_a=float(cv2.contourArea(cv2.convexHull(a[mask.ravel()==1]))) if n>=3 else 0
        hull_b=float(cv2.contourArea(cv2.convexHull(b[mask.ravel()==1]))) if n>=3 else 0
        rows.append(dict(split_a=rec[i]['split'],image_a=rec[i]['image'],split_b=rec[j]['split'],image_b=rec[j]['image'],
                         cross_split=rec[i]['split']!=rec[j]['split'],ratio_matches=len(good),ransac_inliers=n,
                         inlier_ratio=n/len(good),hull_area_a=hull_a,hull_area_b=hull_b,
                         status='local_feature_candidate_requires_visual_review'))
    with (OUT/'local_feature_candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['split_a','image_a','split_b','image_b','cross_split','ratio_matches','ransac_inliers','inlier_ratio','hull_area_a','hull_area_b','status']);w.writeheader();w.writerows(rows)
    print(json.dumps(rows,indent=2),flush=True)


if __name__=='__main__':main()
