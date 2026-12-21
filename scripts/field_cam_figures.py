"""Render comparisons from measured validation maps only."""
from field_cam_compare import OUT, RELEASE, COMBOS, ZipFile, decode, panels, pd, np, TF, hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

sample=pd.read_csv(OUT/'sample.csv').set_index('id')
measure=pd.read_csv(OUT/'measurements.csv')
maps=np.load(OUT/'maps.npz')
labels=['Early blight','Late blight','Healthy']
selected={r.label:i for i,r in sample.groupby('label',sort=False).head(1).iterrows()}
standard=measure.query("method=='Grad-CAM' and resolution==7")
selected['weak_deletion']=int(standard.nsmallest(1,'gap').id.iloc[0])
selected['flip_sensitive']=int(standard.nsmallest(1,'flip').id.iloc[0])
figdir=OUT/'figures'
figdir.mkdir(exist_ok=True)
with ZipFile(RELEASE/'validation.zip') as z:
    for name,i in selected.items():
        r=sample.loc[i]
        raw=z.read(r.path)
        assert hashlib.sha256(raw).hexdigest()==r.sha256
        im=decode(raw,r.path)
        s=standard[standard.id==i].iloc[0]
        fig,axes=plt.subplots(2,7,figsize=(17.8,6.45),facecolor='#f6f7f4')
        fig.subplots_adjust(left=.023,right=.978,bottom=.14,top=.799,wspace=.045,hspace=.06)
        title=r.label.replace('_',' ').title()
        fig.text(.023,.922,title+'   /   Validation '+str(i),size=20,weight='bold',color='#103f39')
        note={'weak_deletion':'Lowest deletion gap','flip_sensitive':'Lowest flip stability'}.get(name,'First seeded example')
        fig.text(.023,.866,f'{note}    •    Frozen MobileNetV2    •    Target class: {labels[int(s.target)]}    •    Positive relevance',size=12,color='#486560')
        for ax in axes.flat:ax.axis('off')
        axes[0,0].imshow(im)
        axes[0,0].set_title('Original RGB')
        axes[1,0].imshow(TF.transforms[0](im))
        axes[1,0].text(.5,.04,'224 × 224 input',transform=axes[1,0].transAxes,color='white',ha='center',bbox=dict(fc='#103f39',ec='none',alpha=.85))
        indices=[6,7,8,9,10,11] if name=='weak_deletion' else [0,1,2,3,6,9]
        for col,j in enumerate(indices,1):
            m,l=COMBOS[j]
            size=[7,14,28][j%3]
            _,heat,overlay=panels(im,'mobilenetv2',maps[f'i{i}_{j}'],.5)
            axes[0,col].set_title(f'{m}  ·  {size}×{size}',fontsize=12,color='#103f39')
            axes[0,col].imshow(heat,interpolation='nearest')
            axes[1,col].imshow(overlay,interpolation='nearest')
        fig.text(.023,.056,'Top: normalized map   /   Bottom: 50% overlay   •   Bilinear interpolation   •   No lesion annotations',fontsize=11,color='#486560')
        fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='inferno'),cax=fig.add_axes([.755,.066,.213,.018]),orientation='horizontal',ticks=[0,.5,1])
        fig.savefig(figdir/f'{name}.png',dpi=125)
        plt.close(fig)
        print(name,i,s.gap,s.flip)
pd.Series(selected,name='id').to_csv(OUT/'examples.csv')
