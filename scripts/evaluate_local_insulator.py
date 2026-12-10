"""调用现有 val.py，额外保存完整精度结果，不修改训练和验证源码。"""
import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
parser=argparse.ArgumentParser()
parser.add_argument('experiment',choices=['M1-000','M1-100','M1-010','M1-001','M1-111'])
parser.add_argument('checkpoint',choices=['best','last'])
parser.add_argument('split',choices=['val','test'])
parser.add_argument('--output',type=Path,required=True,help='完整精度指标JSON输出目录')
a=parser.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
import numpy as np
import torch
from ultralytics.utils.callbacks.base import default_callbacks
from ultralytics.utils.metrics import smooth

capture={}
def collect(v):
 capture.update(images=int(v.seen),support=np.asarray(v.nt_per_class).astype(int).tolist(),
                confusion=np.asarray(v.confusion_matrix.matrix).tolist(),
                confusion_conf=float(v.confusion_matrix.conf),
                confusion_iou=float(v.confusion_matrix.iou_thres))
default_callbacks['on_val_end'].append(collect)

weights=ROOT/f'runs/train/local-{a.experiment}-insulator-4cls-no-glassdirty-b4/weights/{a.checkpoint}.pt'
name=f'local-b4-no-gd-{a.experiment}-{a.checkpoint}-{a.split}'
assert not (ROOT/'runs/val'/name).exists(),name
sys.argv=[str(ROOT/'val.py'),'--weights',str(weights),'--data',str(ROOT/'configs/datasets/insulator-4cls-no-glassdirty.yaml'),
          '--split',a.split,'--batch','4','--workers','1','--imgsz','640','--name',name]
command=sys.argv.copy()
ns=runpy.run_path(str(ROOT/'val.py'),run_name='__main__')
r=ns['result'];box=r.box
ids=np.asarray(box.ap_class_index,dtype=int)
assert ids.tolist()==[0,1,2,3]
assert capture['images']==(172 if a.split=='val' else 174),capture
assert capture['support']==([163,95,35,230] if a.split=='val' else [186,130,16,225]),capture
per=[]
for i,c in enumerate(ids):
 per.append({'class_id':int(c),'class':r.names[int(c)],'support':capture['support'][int(c)],
             'P':float(box.p[i]),'R':float(box.r[i]),'F1':float(box.f1[i]),
             'mAP50':float(box.ap50[i]),'mAP75':float(box.all_ap[i,5]),'mAP50-95':float(box.ap[i]),
             'AP_IoU50_to_95':np.asarray(box.all_ap[i]).tolist()})
keys=['P','R','F1','mAP50','mAP75','mAP50-95']
overall={k:float(np.mean([p[k] for p in per])) for k in keys}
defect={k:float(np.mean([p[k] for p in per if p['class_id']!=0])) for k in keys}
conf=None
if hasattr(box,'f1_curve') and hasattr(box,'px'):
 idx=int(smooth(np.asarray(box.f1_curve).mean(0),0.1).argmax())
 conf=float(np.asarray(box.px)[idx])
record={'experiment':a.experiment,'checkpoint':a.checkpoint,'split':a.split,'batch':4,'imgsz':640,'half':False,
        'command':[sys.executable,*command],'weights':str(weights),'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
        'weights_bytes':weights.stat().st_size,'save_dir':str(r.save_dir),'overall':overall,'defect_macro':defect,
        'per_class':per,'capture':capture,'P_R_F1_confidence':conf,'validation_speed_ms':r.speed,
        'model_info':{'layers':int(ns['n_l']),'parameters':int(ns['n_p']),'GFLOPs':float(ns['flops'])},
        'GPU':torch.cuda.get_device_name(0),'torch':torch.__version__,'numpy':np.__version__,
        'F1_definition':'mean of per-class F1 at the global smoothed macro-F1 maximum, as in val.py'}
for dest in [a.output/f'{a.experiment}-{a.checkpoint}-{a.split}.json',Path(r.save_dir)/'metrics.json']:
 dest.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
print('EXACT_METRICS',json.dumps({'overall':overall,'defect':defect},ensure_ascii=False),flush=True)
