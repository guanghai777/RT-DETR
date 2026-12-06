#!/usr/bin/env python3
"""Read-only EPRI audit: inventory, geometry, scales, D4 duplicates and review assets.

Run with the repository's mujoco310 Python. Outputs never enter dataset folders.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['broken', 'flash', 'good', 'string']
COLORS = ['#ff394f', '#ffb000', '#22e788', '#45bcff']
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
SMALL = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
RES = Image.Resampling.LANCZOS


def write_csv(path, rows, fields=None):
    rows = list(rows)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transforms(im):
    for k in range(4):
        r = im.rotate(90*k, expand=True)
        yield r
        yield ImageOps.mirror(r)


def hashes(im):
    ph, dh = [], []
    for v in transforms(im):
        a = np.asarray(v.convert('L').resize((32, 32), RES), dtype=float)
        d = dctn(a, norm='ortho')[:8, :8].reshape(-1)
        ph.append(int.from_bytes(np.packbits(d > np.median(d[1:])).tobytes(), 'big'))
        a = np.asarray(v.convert('L').resize((9, 8), RES))
        dh.append(int.from_bytes(np.packbits(a[:, :-1] > a[:, 1:]).tobytes(), 'big'))
    return ph, dh


def panel(im, boxes, width=1800, crop=None, show=True):
    W, H = im.size
    if crop is None:
        crop = (0, 0, W, H)
    x0, y0, x1, y1 = crop
    pic = im.crop(crop).convert('RGB')
    pic.thumbnail((width, width), RES)
    sx, sy = pic.width/(x1-x0), pic.height/(y1-y0)
    if show:
        d = ImageDraw.Draw(pic)
        for b in boxes:
            c, x, y, w, h = b['class_id'], b['x'], b['y'], b['w'], b['h']
            r = ((x-w/2)*W, (y-h/2)*H, (x+w/2)*W, (y+h/2)*H)
            if r[2] < x0 or r[0] > x1 or r[3] < y0 or r[1] > y1:
                continue
            rr = ((r[0]-x0)*sx, (r[1]-y0)*sy, (r[2]-x0)*sx, (r[3]-y0)*sy)
            color = COLORS[c]
            d.rectangle(rr, outline=color, width=2)
            text = f'{NAMES[c]} #{b["line"]}'
            tx, ty = max(0, rr[0]), max(0, rr[1]-19)
            d.rectangle((tx, ty, tx+len(text)*10, ty+19), fill='black')
            d.text((tx, ty), text, font=SMALL, fill=color)
    return pic


def sheet(items, out, cols=2, cell=(1000, 760)):
    canvas = Image.new('RGB', (cols*cell[0], math.ceil(len(items)/cols)*cell[1]), '#181d26')
    d = ImageDraw.Draw(canvas)
    for i, (title, path) in enumerate(items):
        im = Image.open(path).convert('RGB')
        im.thumbnail((cell[0]-12, cell[1]-50), RES)
        x, y = (i%cols)*cell[0], (i//cols)*cell[1]
        canvas.paste(im, (x+(cell[0]-im.width)//2, y+46))
        d.text((x+8, y+4), title, font=FONT, fill='white')
    canvas.save(out, quality=92)


def render_details(records, out):
    """Render explicit review regions; coordinates do not modify annotations."""
    (out/'test/details').mkdir(exist_ok=True)
    tests=[r for r in records if r['split']=='test']
    regions={2:(.31,.53,.53,.82),5:(.4,.23,.61,.46),12:(.34,.70,.61,.83),
             26:(.47,.1,.59,.87),27:(.375,.74,.47,.94),39:(.44,.2,.59,.45),
             46:(0,.23,.36,.52),52:(.8,.45,.96,1),54:(.82,.68,1,1),61:(.32,0,.56,.17),
             76:(.39,.44,.51,.55),81:(.34,.41,.53,.55),83:(.42,.85,.53,1),
             86:(.46,.87,.58,1),87:(.5,.45,.65,.57),88:(.49,.43,.63,.55)}
    for n,crop in regions.items():
        r=tests[n-1]
        with Image.open(ROOT/r['image_path']) as source:
            im=source.convert('RGB')
        W,H=im.size
        crop=tuple(int(v*(W if i%2==0 else H)) for i,v in enumerate(crop))
        items=[]
        for show in [False,True]:
            fp=out/'test/details'/f'T{n:02d}_{"annotated" if show else "raw"}.jpg'
            panel(im,r['boxes'],width=1400,crop=crop,show=show).save(fp,quality=96)
            items.append(('annotations' if show else 'raw crop',fp))
        sheet(items,out/'test/details'/f'T{n:02d}_comparison.jpg',cell=(1000,850))
    r=next(r for r in records if r['split']=='valid' and r['image'].startswith('img_328_'))
    with Image.open(ROOT/r['image_path']) as source:
        im=source.convert('RGB')
    p=panel(im,r['boxes']);d=ImageDraw.Draw(p);b=next(b for b in r['boxes'] if b['line']==3)
    x,y=b['x']*p.width,b['y']*p.height
    d.ellipse((x-20,y-20,x+20,y+20),outline='red',width=4)
    d.text((x+25,y),'2x2 px broken #3',fill='red')
    p.save(out/'test/details/valid_img328_tiny.jpg',quality=95)
    W,H=im.size
    crop=((b['x']-.07)*W,(b['y']-.07)*H,(b['x']+.07)*W,(b['y']+.07)*H)
    panel(im,r['boxes'],crop=crop).save(out/'test/details/valid_img328_tiny_crop.jpg',quality=95)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=ROOT/'runs/dataset-audit/EPRI_v11_mirror4_2026-12-06')
    args = ap.parse_args()
    out = args.output.resolve()
    ds = ROOT/'datasets/EPRI_v11_mirror4'
    if out.is_relative_to(ROOT/'datasets'):
        raise ValueError('Audit output must be outside datasets')
    out.mkdir(parents=True, exist_ok=True)
    for d in ['test/annotated', 'test/raw', 'test/strings', 'test/contact', 'duplicates', 'figures']:
        (out/d).mkdir(parents=True, exist_ok=True)
    issues, records, objects, integrity, configs = [], [], [], [], []
    for cp in [ds/'data.yaml', ROOT/'configs/datasets/EPRI_v11_mirror4.yaml']:
        y = yaml.safe_load(cp.read_text())
        configs.append(dict(path=str(cp.relative_to(ROOT)), nc=y['nc'], names=y['names'],
                            names_match=y['names'] == NAMES,
                            resolved_splits={s:str((cp.parent/y[s]).resolve()) for s in ['train','val','test']}))
    manifest = list(csv.DictReader((ds/'manifest.csv').open()))
    man = {(r['split'], r['derived']):r for r in manifest}
    allpaths = [(s,p) for s in ['train','valid','test'] for p in sorted((ds/s/'images').iterdir()) if p.suffix.lower() in EXT]

    def read(item):
        split, p = item
        lp = ds/split/'labels'/p.with_suffix('.txt').name
        rec = dict(split=split, image=p.name, image_path=str(p.relative_to(ROOT)),
                   sha256=sha(p), label_sha256=sha(lp) if lp.exists() else '', boxes=[])
        local = []
        with Image.open(p) as im:
            im.load()
            rgb = im.convert('RGB')
            W,H = rgb.size
            rec.update(width=W, height=H, exif_orientation=im.getexif().get(274, 1),
                       pixel_sha256=hashlib.sha256(f'{W},{H}:'.encode()+rgb.tobytes()).hexdigest())
            sm = rgb.copy()
            sm.thumbnail((256,256), RES)
            rec['phash'], rec['dhash'] = hashes(sm)
            # Canonicalize a small grayscale copy solely for candidate verification.
            rec['_thumb'] = np.asarray(sm.convert('L').resize((160,160), RES), dtype=np.float32)
        if not lp.exists():
            local.append(dict(split=split,image=p.name,line=0,kind='missing_label',detail='missing label file'))
        else:
            for line, txt in enumerate(lp.read_text(encoding='utf-8-sig').splitlines(), 1):
                if not txt.strip():
                    continue
                try:
                    c,x,y,w,h = map(float,txt.split())
                    if not all(math.isfinite(z) for z in [c,x,y,w,h]) or not c.is_integer() or int(c) not in range(4):
                        raise ValueError('class or nonfinite value')
                    if not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1):
                        raise ValueError('center or dimensions outside normalized range')
                    edges = [x-w/2,y-h/2,x+w/2,y+h/2]
                    if min(edges[:2]) < -1e-6 or max(edges[2:]) > 1+1e-6:
                        local.append(dict(split=split,image=p.name,line=line,kind='out_of_bounds',detail=str(edges)))
                    rec['boxes'].append(dict(line=line,class_id=int(c),category=NAMES[int(c)],x=x,y=y,w=w,h=h))
                except ValueError as e:
                    local.append(dict(split=split,image=p.name,line=line,kind='invalid_row',detail=f'{e}: {txt}'))
        seen=set()
        for b in rec['boxes']:
            key=tuple(b[k] for k in ['class_id','x','y','w','h'])
            if key in seen:
                local.append(dict(split=split,image=p.name,line=b['line'],kind='duplicate_row',detail=str(key)))
            seen.add(key)
        if not rec['boxes']:
            local.append(dict(split=split,image=p.name,line=0,kind='empty_label',detail='no parseable boxes'))
        return rec, local

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(rec,local) in enumerate(pool.map(read, allpaths), 1):
            records.append(rec)
            issues.extend(local)
            if i%100 == 0:
                print(f'Inventory {i}/{len(allpaths)}', flush=True)
    print('Inventory complete', flush=True)
    summary = {}
    for split in ['train','valid','test']:
        rr = [r for r in records if r['split']==split]
        summary[split] = dict(images=len(rr),instances=sum(len(r['boxes']) for r in rr),
             instances_per_class=dict(Counter(b['category'] for r in rr for b in r['boxes'])),
             images_per_class=dict(Counter(c for r in rr for c in {b['category'] for b in r['boxes']})),
             source_images=sum('__mirror_' not in r['image'] for r in rr))
        ims = {Path(r['image']).stem for r in rr}
        for lp in (ds/split/'labels').glob('*.txt'):
            if lp.stem not in ims:
                issues.append(dict(split=split,image=lp.name,line=0,kind='orphan_label',detail='no matching image'))
    bykey = {(r['split'],r['image']):r for r in records}
    for r in records:
        W,H = r['width'],r['height']
        m=man.get((r['split'],r['image']))
        if not m:
            integrity.append(dict(split=r['split'],image=r['image'],kind='missing_manifest'))
        else:
            sp = ROOT/'datasets/EPRI_v11'/r['split']/'images'/m['source']
            sl = sp.parent.parent/'labels'/sp.with_suffix('.txt').name
            if m['transform']=='original':
                if sha(sp)!=r['sha256'] or sha(sl)!=r['label_sha256']:
                    integrity.append(dict(split=r['split'],image=r['image'],kind='source_bytes_mismatch'))
            else:
                source=bykey[(r['split'],m['source'])]
                expected=[]
                for b in source['boxes']:
                    expected.append([b['class_id'],1-b['x'] if m['transform'] in ['h','d'] else b['x'],
                                     1-b['y'] if m['transform'] in ['v','d'] else b['y'],b['w'],b['h']])
                actual=[[b[k] for k in ['class_id','x','y','w','h']] for b in r['boxes']]
                if np.shape(expected)!=np.shape(actual) or not np.allclose(expected,actual,rtol=0,atol=1e-8):
                    integrity.append(dict(split=r['split'],image=r['image'],kind='mirror_label_mismatch'))
                if (W,H)!=(source['width'],source['height']):
                    integrity.append(dict(split=r['split'],image=r['image'],kind='mirror_resolution_mismatch'))
        for b in r['boxes']:
            row=dict(split=r['split'],image=r['image'],line=b['line'],category=b['category'],
                     x=b['x'],y=b['y'],w=b['w'],h=b['h'],raw_w=b['w']*W,raw_h=b['h']*H,
                     relative_area=b['w']*b['h'],is_original='__mirror_' not in r['image'])
            for mode,(bw,bh) in {'stretch640':(b['w']*640,b['h']*640),
                                   'letterbox640':(b['w']*W*640/max(W,H),b['h']*H*640/max(W,H))}.items():
                row.update({mode+'_w':bw,mode+'_h':bh,mode+'_short':min(bw,bh),mode+'_area':bw*bh})
            objects.append(row)
    write_csv(out/'objects.csv',objects)
    write_csv(out/'size_outliers.csv',[r for r in objects if min(r['raw_w'],r['raw_h'])<4 or r['stretch640_short']<4],list(objects[0]))
    write_csv(out/'automatic_issues.csv',issues,['split','image','line','kind','detail'])
    write_csv(out/'integrity_issues.csv',integrity,['split','image','kind'])
    scales=[]
    for split in ['train','valid','test','all','originals_only']:
        for c in NAMES:
            rows=[o for o in objects if o['category']==c and (split=='all' or o['split']==split or split=='originals_only' and o['is_original'])]
            for mode in ['stretch640','letterbox640']:
                a=np.array([r[mode+'_area'] for r in rows]); s=np.array([r[mode+'_short'] for r in rows])
                scales.append(dict(split=split,category=c,mode=mode,n=len(rows),
                    short_p10=float(np.percentile(s,10)),short_p50=float(np.median(s)),short_p90=float(np.percentile(s,90)),
                    small_n=int(sum(a<1024)),medium_n=int(sum((a>=1024)&(a<9216))),large_n=int(sum(a>=9216)),
                    short_lt4_n=int(sum(s<4)),short_lt8_n=int(sum(s<8)),short_lt16_n=int(sum(s<16)),
                    raw_short_p50=float(np.median([min(o['raw_w'],o['raw_h']) for o in rows])),
                    relative_area_p50=float(np.median([o['relative_area'] for o in rows]))))
    write_csv(out/'class_scales.csv',scales)
    write_csv(out/'class_counts.csv',[dict(split=s,category=c,images=summary[s]['images_per_class'].get(c,0),instances=summary[s]['instances_per_class'].get(c,0)) for s in summary for c in NAMES])
    # Exact duplicates cover every physical image. Perceptual comparisons operate
    # on all 488 source images in eight orientations, then expand mirror families.
    exact=[]
    for i,a in enumerate(records):
        for b in records[i+1:]:
            if a['sha256']==b['sha256'] or a['pixel_sha256']==b['pixel_sha256']:
                exact.append(dict(split_a=a['split'],image_a=a['image'],split_b=b['split'],image_b=b['image'],
                                  kind='file_exact' if a['sha256']==b['sha256'] else 'pixel_exact',cross_split=a['split']!=b['split']))
    write_csv(out/'exact_duplicates.csv',exact,['split_a','image_a','split_b','image_b','kind','cross_split'])
    base=[r for r in records if '__mirror_' not in r['image']]
    candidates=[]
    for i,a in enumerate(base):
        for b in base[i+1:]:
            dp=min((a['phash'][0]^h).bit_count() for h in b['phash'])
            dd=min((a['dhash'][0]^h).bit_count() for h in b['dhash'])
            if dp>14 and dd>10:
                continue
            aa=a['_thumb']; bb=b['_thumb']
            scores=[]
            for k in range(4):
                v=np.rot90(bb,k)
                for z in [v,np.fliplr(v)]:
                    corr=float(np.corrcoef(aa.ravel(),z.ravel())[0,1])
                    scores.append((corr,float(np.abs(aa-z).mean())))
            corr,mad=max(scores)
            candidates.append(dict(split_a=a['split'],image_a=a['image'],split_b=b['split'],image_b=b['image'],
                cross_split=a['split']!=b['split'],phash_distance=dp,dhash_distance=dd,corr=corr,thumbnail_mae=mad,
                status='unreviewed_candidate'))
    write_csv(out/'near_duplicates.csv',candidates,['split_a','image_a','split_b','image_b','cross_split','phash_distance','dhash_distance','corr','thumbnail_mae','status'])
    print(f'Duplicates: exact={len(exact)}, source candidates={len(candidates)}, cross={sum(x["cross_split"] for x in candidates)}',flush=True)
    # All cross-split candidates receive a visual comparison, not just high correlation pairs.
    for i,pair in enumerate([x for x in candidates if x['cross_split']],1):
        items=[]
        for side in ['a','b']:
            r=bykey[(pair['split_'+side],pair['image_'+side])]
            im=Image.open(ROOT/r['image_path']).convert('RGB')
            fp=out/'duplicates'/f'pair_{i:03d}_{side}.jpg'
            panel(im,r['boxes'],width=1300).save(fp,quality=92)
            items.append((f'{r["split"]}/{r["image"].split("_jpg")[0]}',fp))
        sheet(items,out/'duplicates'/f'pair_{i:03d}.jpg',cell=(1050,850))
        pair['visualization']=f'duplicates/pair_{i:03d}.jpg'
    tests=[r for r in records if r['split']=='test']
    cropitems=[]
    for idx,r in enumerate(tests,1):
        p=ROOT/r['image_path']; im=Image.open(p).convert('RGB'); W,H=im.size
        stem=p.stem
        panel(im,r['boxes']).save(out/'test/annotated'/f'{stem}.jpg',quality=94)
        panel(im,r['boxes'],show=False).save(out/'test/raw'/f'{stem}.jpg',quality=94)
        for b in r['boxes']:
            if b['class_id']!=3:
                continue
            pad=.025
            crop=(max(0,int((b['x']-b['w']/2-pad)*W)),max(0,int((b['y']-b['h']/2-pad)*H)),
                  min(W,int((b['x']+b['w']/2+pad)*W)),min(H,int((b['y']+b['h']/2+pad)*H)))
            fp=out/'test/strings'/f'{stem}__line_{b["line"]}.jpg'
            panel(im,r['boxes'],width=1800,crop=crop).save(fp,quality=94)
            cropitems.append((f'T{idx:02d} {p.name.split("_jpg")[0]} string #{b["line"]}',fp))
        r['review_id']=f'T{idx:02d}'
        r['annotated']=f'test/annotated/{stem}.jpg'
        r['raw']=f'test/raw/{stem}.jpg'
    for i in range(0,len(tests),4):
        items=[]
        for r in tests[i:i+4]:
            cc=Counter(b['category'] for b in r['boxes'])
            title=f'{r["review_id"]} {r["image"].split("_jpg")[0]} B{cc["broken"]} F{cc["flash"]} G{cc["good"]} S{cc["string"]}'
            items.append((title,out/r['annotated']))
        sheet(items,out/'test/contact'/f'test_{i//4+1:02d}.jpg')
    for i in range(0,len(cropitems),4):
        sheet(cropitems[i:i+4],out/'test/contact'/f'strings_{i//4+1:02d}.jpg',cell=(1000,850))
    # Match all test images against the locally supplied original IDID test images.
    original_test=ROOT/'datasets/IDID_V1.2/Test_IDID/Test'
    orig=[]
    for p in sorted(original_test.iterdir()):
        if p.suffix.lower() not in EXT:
            continue
        with Image.open(p) as im:
            orientation=im.getexif().get(274,1)
            im.draft('RGB',(256,256))
            for k,v in enumerate(transforms(im.convert('L'))):
                a=np.asarray(v.resize((160,160),RES),dtype=np.float32)
                orig.append((p,k,a,orientation))
    matches=[]
    for r in tests:
        a=r['_thumb']; scores=[]
        for p,k,b,orientation in orig:
            scores.append((float(np.corrcoef(a.ravel(),b.ravel())[0,1]),float(np.abs(a-b).mean()),p,k,orientation))
        corr,mad,p,k,orientation=max(scores,key=lambda x:x[0])
        matches.append(dict(review_id=r['review_id'],image=r['image'],original_image=p.name,orientation_index=k,source_exif=orientation,corr=corr,thumbnail_mae=mad,
                            verdict='same_photo_candidate' if corr>.99 else 'needs_review'))
    write_csv(out/'idid_test_mapping.csv',matches)
    # Structural review cues: conflicting labels, near-identical boxes, orphan discs.
    cues=[]
    for r in records:
        discs=[b for b in r['boxes'] if b['class_id']<3]; parents=[b for b in r['boxes'] if b['class_id']==3]
        for i,a in enumerate(discs):
            ax1,ay1,ax2,ay2=a['x']-a['w']/2,a['y']-a['h']/2,a['x']+a['w']/2,a['y']+a['h']/2
            cover=0
            for b in parents:
                inter=max(0,min(ax2,b['x']+b['w']/2)-max(ax1,b['x']-b['w']/2))*max(0,min(ay2,b['y']+b['h']/2)-max(ay1,b['y']-b['h']/2))
                cover=max(cover,inter/(a['w']*a['h']))
            if cover<.8:
                cues.append(dict(split=r['split'],image=r['image'],line=a['line'],kind='disc_outside_string_80pct',detail=f'coverage={cover:.4f}'))
            for b in discs[i+1:]:
                inter=max(0,min(ax2,b['x']+b['w']/2)-max(ax1,b['x']-b['w']/2))*max(0,min(ay2,b['y']+b['h']/2)-max(ay1,b['y']-b['h']/2))
                iou=inter/(a['w']*a['h']+b['w']*b['h']-inter)
                if iou>.6:
                    cues.append(dict(split=r['split'],image=r['image'],line=a['line'],kind='disc_overlap_iou_gt_0.6',detail=f'line={b["line"]}; classes={a["category"]},{b["category"]}; IoU={iou:.4f}'))
    write_csv(out/'structural_review_candidates.csv',cues,['split','image','line','kind','detail'])
    inv=[]
    for r in records:
        inv.append({k:v for k,v in r.items() if k not in ['_thumb','boxes','phash','dhash']})
    (out/'inventory.json').write_text(json.dumps(inv,indent=2),encoding='utf-8')
    (out/'annotations.json').write_text(json.dumps([{k:v for k,v in r.items() if k not in ['_thumb','phash','dhash']} for r in records],indent=2),encoding='utf-8')
    render_details(records,out)
    payload=dict(dataset=str(ds),date='2026-12-06',configs=configs,splits=summary,
                 geometry_issue_count=len(issues),integrity_issue_count=len(integrity),
                 exact_pairs=len(exact),near_source_candidates=len(candidates),cross_split_candidates=[c for c in candidates if c['cross_split']],
                 official_test_mapping=dict(local_originals=len(orig)//8,matched=sum(m['corr']>.99 for m in matches),unique_matches=len({m['original_image'] for m in matches if m['corr']>.99}),method='160px grayscale correlation with eight orientations; corr>0.99'),
                 structural_cues=dict(Counter(x['kind'] for x in cues)))
    (out/'summary.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    # Standard plots, independent of the detector or training environment.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ci,c in enumerate(NAMES):
        vals=[o['stretch640_short'] for o in objects if o['category']==c and o['is_original']]
        axes[0].hist(vals,bins=np.linspace(0,240,49),histtype='step',label=c,color=COLORS[ci])
        vals=sorted(vals); axes[1].plot(vals,np.arange(1,len(vals)+1)/len(vals),label=c,color=COLORS[ci])
    for ax in axes:
        ax.axvline(8,color='gray',linestyle=':'); ax.axvline(16,color='gray',linestyle='--'); ax.set_xlabel('Short side at 640 stretch (pixels)'); ax.legend()
    axes[0].set_ylabel('Objects (488 source images)'); axes[1].set_ylabel('Cumulative fraction'); axes[1].set_xlim(0,200)
    fig.tight_layout(); fig.savefig(out/'figures/size_distribution.png',dpi=180); fig.savefig(out/'figures/size_distribution.pdf'); plt.close(fig)
    def verify_unchanged(r):
        p=ROOT/r['image_path']; lp=p.parent.parent/'labels'/p.with_suffix('.txt').name
        changed=[]
        if sha(p)!=r['sha256']:changed.append(str(p))
        if lp.exists() and sha(lp)!=r['label_sha256']:changed.append(str(lp))
        return changed
    with ThreadPoolExecutor(max_workers=4) as pool:
        changes=[p for row in pool.map(verify_unchanged,records) for p in row]
    immutable=dict(checked_images=len(records),checked_labels=len(records),sha256_changes_since_initial_scan=changes,
                   scope='all image and label files in EPRI_v11_mirror4',original_files_modified=bool(changes))
    (out/'immutability_verification.json').write_text(json.dumps(immutable,indent=2))
    print(json.dumps(payload,indent=2),flush=True)


if __name__=='__main__':
    main()
