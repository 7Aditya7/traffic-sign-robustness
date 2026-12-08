"""Desktop annotation: click polygon vertices, Enter to finish each polygon; close window to abort. Run from project directory."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
from PIL import Image
from p3_utils import rasterize
root=Path('annotations')
for path in sorted((root/'images').glob('*.png')):
    dest=root/(path.stem+'.json')
    if dest.exists(): continue
    image=Image.open(path); w,h=image.size
    print('Image',path.stem,'[a]nnotate / [s]kip / [q]uit')
    choice=input('Choice [a]: ').strip().lower()
    if choice=='q': break
    if choice=='s': dest.write_text(json.dumps({'skip':input('Reason: ')})); continue
    def polygon(name):
        fig,ax=plt.subplots(); ax.imshow(image); ax.set_title(name+' — click vertices, Enter to finish'); ax.set_xlim(-.5,w-.5); ax.set_ylim(h-.5,-.5)
        pts=plt.ginput(n=-1,timeout=0); plt.close(fig)
        if len(pts)<3: raise ValueError('Need at least three vertices')
        return [[float(x),float(y)] for x,y in pts]
    try:
        a={'outer':polygon('Outer sign outline'),'inner':polygon('Inner edge of border'),'symbol':[polygon('Symbol region')]}
        while input('Add another symbol polygon? [y/N]: ').lower()=='y': a['symbol'].append(polygon('Additional symbol region'))
        masks=rasterize(a,h,w); fig,axs=plt.subplots(1,2); axs[0].imshow(image); axs[1].imshow(masks.argmax(0),cmap='tab10',vmin=0,vmax=3); plt.show()
        if input('Accept mask? [y/N]: ').lower()=='y': dest.write_text(json.dumps(a,indent=2))
    except ValueError as e: print('Not saved:',e)
