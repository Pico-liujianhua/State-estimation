import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
from pathlib import Path
from engine import e,original,infer,Rotation,np
from review import summary

if __name__=='__main__':
    with (Path(__file__).parent.parent/'五折逐记录评估.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['留出场景','种子','预测时域 ms','方法','有效帧','RMSE °','MAE °','P95 °','最大值 °'])
        for name in e.RECORDS:
            r=infer(original(name))
            with np.load(e.OUT/f'trace_{name}.npz') as data:
                diff=e.distance(Rotation.from_quat(r['pred']),Rotation.from_quat(data['graph_slstm_xyzw_11']))
                assert diff.max()<1e-6
            for row in summary(r):
                writer.writerow([name,11,50,*row])
            print(name,len(diff),diff.max(),flush=True)
