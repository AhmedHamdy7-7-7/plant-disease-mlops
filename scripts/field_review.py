"""Stage 6 exploratory sensitivity. Freeze exclusions before reading predictions."""
import json
from io import BytesIO
from zipfile import ZipFile
import cv2
import pandas as pd
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from v2_artifacts import BASE, RELEASE, FINAL, LABELS, SEAL, MODELS, read, digest, require

OUT=BASE/'stage6'
XAI=BASE/'results/xai/20261221T031414_113066Z'
E=FINAL/'evidence'
def verify():
    require(digest(RELEASE/'split_lock.json')==SEAL,'release')
    for name,h in read(RELEASE/'split_lock.json')['files'].items():
        if name in ['release_manifest.csv','train.zip','validation.zip','test.zip']:
            require(digest(RELEASE/name)==h,name)
    for root in [XAI,FINAL]:
        require(digest(root/'evidence.zip')==read(root/'COMPLETE.json')['evidence_sha256'],root)
        with ZipFile(root/'evidence.zip') as z:
            for name in z.namelist():
                require(z.read(name)==(root/'evidence'/name).read_bytes(),name)

def review(df,pairs):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    sift=cv2.SIFT_create(nfeatures=2000)
    match=cv2.BFMatcher()
    stats=[]
    for i,r in enumerate(pairs.itertuples()):
        images=[]
        desc=[]
        for ident,h in [(r.query_id,r.query_sha256),(r.reference_id,r.reference_sha256)]:
            row=df.loc[ident]
            with ZipFile(RELEASE/row.archive_file) as z: raw=z.read(row.path)
            import hashlib
            require(hashlib.sha256(raw).hexdigest()==row.sha256==h,ident)
            im=ImageOps.exif_transpose(Image.open(BytesIO(raw))).convert('RGB')
            images.append(im)
            desc.append(sift.detectAndCompute(np.asarray(im.convert('L')),None))
        (ka,da),(kb,db)=desc
        good=[m for m,n in match.knnMatch(da,db,k=2) if m.distance<.72*n.distance]
        count=0
        coverage=0
        if len(good)>=8:
            a=np.float32([ka[m.queryIdx].pt for m in good])
            b=np.float32([kb[m.trainIdx].pt for m in good])
            _,mask=cv2.findHomography(a,b,cv2.RANSAC,4)
            if mask is not None:
                count=int(mask.sum())
                if count>=3: coverage=cv2.contourArea(cv2.convexHull(a[mask.ravel()==1]))/np.prod(images[0].size)
        dates=pd.to_datetime([r.query_exif_time,r.reference_exif_time],format='%Y:%m:%d %H:%M:%S')
        gap=abs((dates[0]-dates[1]).total_seconds())
        stats.append([len(good),count,round(coverage,4),gap])
        print(r.pair,len(good),count,round(coverage,3),gap)
        if i%6==0: sheet=Image.new('RGB',(1080,3*228),'white')
        original=Image.new('RGB',(sum(im.width for im in images),max(im.height for im in images)))
        for j,im in enumerate(images):
            original.paste(im,(j*images[0].width,0))
            small=ImageOps.contain(im,(251,220))
            sheet.paste(small,((i%2)*540+30+j*252,(i%6//2)*228))
        original.save(OUT/(r.pair+'.jpg'),quality=96)
        ImageDraw.Draw(sheet).text(((i%2)*540,(i%6//2)*228+4),r.pair,fill='black')
        if i%6==5 or i==len(pairs)-1: sheet.save(OUT/f'grid{i//6}.jpg',quality=92)
    pairs[['sift_matches','sift_inliers','query_hull_fraction','seconds_apart']]=stats
    pairs.to_csv(OUT/'geometry.csv',index=False)
    notes=[
        "Matching curved midrib and pale fleck positions despite focus change",
        "Aligned corrugated vein network under slight rotation",
        "Broad alignment of secondary veins with additional left margin visible",
        "Repeated lower forks and upper cells over shifted crop",
        "Same asymmetric lesion constellation including large lower blotch and paired upper marks",
        "Three seconds apart and similar branching but crop changes and too few correspondences",
        "Shared fine texture and fork spacing under changed angle",
        "Same central vein junctions and wrinkled surface in wider framing",
        "Similar central rib but secondary vein angles differ without stable alignment",
        "Upper fan and lower branch positions align under small shift",
        "Different orientations and limited detail prevent reliable matching",
        "Rotated branching pattern and short interval with limited geometric support",
        "Dense matching granular surface and diagonal secondary rib",
        "Nearby captures and similar reflective streaks but sparse matches",
        "Matching pale spots, lower blemish and upper fork",
        "Repeated branch junctions and lighting boundary across horizontal rib",
        "Shared fine network and distinctive curved cell boundaries",
        "Similar rib with displaced branching and insufficient feature support",
        "Concordant angled branch and fine vein cells despite crop change",
        "Same lower lesion margins and small satellite marks as reference in P05",
        "Similar radiating veins but too few stable correspondences",
        "Different fork arrangement, no supported transform",
        "Similar horizontal composition but different lower network",
        "Offset vein junctions, weak detail and different dates",
        "Similar midrib orientation but different upper vein geometry",
        "Different edge and vein arrangement with no reliable alignment"]
    pairs['proposal']=['likely related views' if i in {1,2,3,4,5,7,8,10,13,15,16,17,19,20}
                       else 'possible related views' if i in {6,12,14}
                       else 'visually similar, possibly distinct' if i in {9,22,23,24,25,26}
                       else 'inconclusive' for i in range(1,27)]
    pairs['AI_visual_note']=notes
    pairs['exact_duplicate']=(pairs.query_sha256==pairs.reference_sha256)|(pairs.query_pixel_sha256==pairs.reference_pixel_sha256)
    pairs['human_status']='pending'
    pairs.to_csv(OUT/'proposals.csv',index=False)
    if not (OUT/'human_review.csv').exists():
        pairs[['pair','proposal','AI_visual_note','sift_inliers','seconds_apart']].assign(
            reviewer='',human_decision='',notes='').to_csv(OUT/'human_review.csv',index=False)

def components(df,pairs):
    parent={i:i for i in df.group_id}
    def find(i):
        while parent[i]!=i: i=parent[i]
        return i
    for r in pairs.itertuples():
        a,b=df.loc[r.query_id],df.loc[r.reference_id]
        require(a.split!=b.split and a.group_id==r.query_group_id and b.group_id==r.reference_group_id,r.pair)
        parent[find(a.group_id)]=find(b.group_id)
    cc=df.group_id.map(find)
    test=df[df.split=='test'].copy()
    test['component']=cc.loc[test.index]
    test['excluded']=test.component.isin(set(cc[df.split!='test']))
    test[['group_id','component','label','excluded']].to_csv(OUT/'exclusions.csv')
    print(test.groupby('excluded').agg({'group_id':'nunique','component':'nunique','label':'size'}),pd.crosstab(test.excluded,test.label))
    return test

def evaluate(test):
    records=[]
    ci=[]
    for scope,rows in [('locked',test),('sensitivity',test[~test.excluded])]:
        groups,codes=pd.factorize(rows.component)
        rng=np.random.default_rng(42)
        matrices=[]
        keys=[]
        for name in MODELS:
            for gen in ['v1','v2']:
                key=gen+'_'+name
                p=pd.read_csv(E/(key+'_test')/'predictions.csv').set_index('id')
                require(p.index.is_unique and set(p.index)==set(test.index) and
                    p.loc[test.index,'sha256'].equals(test.sha256) and p.loc[test.index,'label'].equals(test.label)
                    and np.array_equal(p.loc[test.index,'target'],test.label.map(LABELS.index)),key)
                m=np.zeros((len(codes),3,3),int)
                np.add.at(m,(groups,p.loc[rows.index,'target'].values,p.loc[rows.index,'pred'].values),1)
                matrices.append(m)
                keys.append(key)
        stack=np.stack(matrices,axis=1).reshape(len(codes),-1)
        def scores(m):
            tp=m.diagonal(axis1=-2,axis2=-1)
            support=m.sum(-1)
            recall=tp/support
            return np.concatenate([np.stack([tp.sum(-1)/support.sum(-1),(2*tp/(support+m.sum(-2))).mean(-1),recall.mean(-1)],-1),recall],-1)
        point=scores(stack.sum(0).reshape(6,3,3))
        boot=[]
        for _ in range(40):
            draws=rng.multinomial(len(codes),np.full(len(codes),1/len(codes)),size=50)
            batch=(draws@stack).reshape(50,6,3,3)
            boot.append(scores(batch[(batch.sum(-1)>0).all((1,2))]))
        boot=np.concatenate(boot)
        cols=['accuracy','macro_f1','balanced_accuracy']+['recall_'+k for k in LABELS]
        def emit(k,pt,s):
            records.append(dict(scope=scope,model=k,n=len(rows),**dict(zip(cols,pt))))
            for metric,(lo,hi) in zip(cols,np.percentile(s,[2.5,97.5],axis=0).T):
                ci.append(dict(scope=scope,model=k,metric=metric,lower=lo,upper=hi,draws=len(s)))
        for i,k in enumerate(keys):
            emit(k,point[i],boot[:,i])
            if i%2:emit('delta_'+k[3:],point[i]-point[i-1],boot[:,i]-boot[:,i-1])
    pd.DataFrame(records).to_csv(OUT/'sensitivity.csv',index=False)
    pd.DataFrame(ci).to_csv(OUT/'bootstrap.csv',index=False)
    print(pd.DataFrame(records).iloc[:,:6].round(5))
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    verify()
    frame=pd.read_csv(RELEASE/'release_manifest.csv').set_index('id')
    pairs=pd.read_csv(XAI/'evidence/pairs/pair_audit.csv')
    require(len(pairs)==26 and pairs.pair.is_unique,'pair count')
    test=components(frame,pairs)
    review(frame,pairs)
    evaluate(test)
