"""Colored geometric patterns for testing software, NOT simulated wildfire scenes."""
from pathlib import Path
import cv2, numpy as np

def generate(root='data/demo'):
    root=Path(root); rng=np.random.default_rng(42)
    for label,name in enumerate(['no_fire','fire']):
        folder=root/name; folder.mkdir(parents=True,exist_ok=True)
        for i in range(80):
            image=rng.integers(15,95,(96,96,3),dtype=np.uint8)
            image=cv2.GaussianBlur(image,(5,5),0)
            for _ in range(5):
                pos=tuple(map(int,rng.integers(12,84,2))); r=int(rng.integers(7,18))
                color=(20,85,230) if label else (160,135,25)
                color=tuple(int(np.clip(c+rng.integers(-18,19),0,255)) for c in color)
                cv2.circle(image,pos,r,color,-1)
            cv2.imwrite(str(folder/f'{i:03}.png'),image)
    # Add one duplicate and a corrupt file to exercise curation.
    (root/'fire'/'duplicate.png').write_bytes((root/'fire'/'000.png').read_bytes())
    (root/'no_fire'/'corrupt.png').write_bytes(b'not an image')
    return root
if __name__=='__main__': generate()
