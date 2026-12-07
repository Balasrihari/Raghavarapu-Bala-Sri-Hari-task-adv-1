"""Local image/video inference. Scores are uncalibrated; no emergency alerts."""
import argparse,csv
from pathlib import Path
import cv2, torch
from pipeline import FireCNN,preprocess,seed_all

class Predictor:
    def __init__(self,path):
        seed_all(); self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        ck=torch.load(path,map_location='cpu',weights_only=True); self.model=FireCNN().to(self.device); self.model.load_state_dict(ck['state_dict']); self.model.eval(); self.threshold=float(ck['threshold']); self.demo=bool(ck['synthetic_demo'])
    @torch.inference_mode()
    def score(self,frame): return float(self.model(preprocess(frame)[None].to(self.device)).sigmoid().item())
    def annotate(self,frame,score,warning):
        result=frame.copy(); color=(0,0,255) if warning else (0,220,0)
        msg=('DEMO PATTERN' if self.demo else 'POSSIBLE FIRE') if warning else ('DEMO BELOW THRESHOLD' if self.demo else 'Below threshold (not safe clearance)')
        cv2.rectangle(result,(0,0),(result.shape[1],min(52,result.shape[0])),(15,15,15),-1)
        scale=max(.25,min(.65,result.shape[1]/570))
        cv2.putText(result,msg,(5,18),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
        cv2.putText(result,f'Score: {score:.3f} | educational only',(5,39),cv2.FONT_HERSHEY_SIMPLEX,scale,(255,255,255),1,cv2.LINE_AA)
        return result

def image_inference(p,source,out):
    frame=cv2.imread(str(source))
    if frame is None: raise ValueError('Unreadable image')
    score=p.score(frame); out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(out),p.annotate(frame,score,score>=p.threshold)): raise IOError('Cannot write image')
    print(f'Fire-class score: {score:.3f}; threshold {p.threshold:.3f}; synthetic demo={p.demo}')
    return score

def video_inference(p,source,out,consecutive=3):
    if consecutive<1: raise ValueError('consecutive must be positive')
    cap=cv2.VideoCapture(str(source)); out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    if not cap.isOpened(): raise ValueError('Unreadable video')
    fps=cap.get(cv2.CAP_PROP_FPS); fps=fps if fps>0 else 25.
    w,h=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); writer=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened(): cap.release(); raise IOError('Cannot create output video')
    count=streak=0
    try:
        with out.with_suffix('.csv').open('w',newline='') as f:
            log=csv.writer(f); log.writerow(['frame','seconds','fire_score','above_threshold','visual_warning','synthetic_demo'])
            while True:
                ok,frame=cap.read()
                if not ok: break
                s=p.score(frame); high=s>=p.threshold; streak=streak+1 if high else 0; warning=streak>=consecutive
                writer.write(p.annotate(frame,s,warning)); log.writerow([count,round(count/fps,3),round(s,5),int(high),int(warning),p.demo]); count+=1
    finally: cap.release(); writer.release()
    if count==0: raise ValueError('No readable frames')
    print(f'Processed {count} frames; output {out}'); return count

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--model',required=True); s=a.add_mutually_exclusive_group(required=True); s.add_argument('--image'); s.add_argument('--video'); a.add_argument('--output',required=True); a.add_argument('--consecutive',type=int,default=3); args=a.parse_args(); p=Predictor(args.model)
    if args.image: image_inference(p,args.image,args.output)
    else: video_inference(p,args.video,args.output,args.consecutive)
