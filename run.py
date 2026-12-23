"""Grouped, out-of-fold EEG classification. Run with Python 3.11."""
from pathlib import Path
from urllib.request import urlopen
import zipfile, hashlib, io
import numpy as np
import pandas as pd
from scipy import signal, stats
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DATA = ROOT / "data"
FS, SEED = 173.61, 42
URL = "https://www.kaggle.com/api/v1/datasets/download/harunshimanto/epileptic-seizure-recognition"
NAME = "Epileptic Seizure Recognition.csv"
DIGEST = "5ac55c71de5df20d2f47c39300c5b61df18ac5d1c40315e586310b794c32a98b"

def load():
    DATA.mkdir(exist_ok=True)
    archive = DATA / "eeg.zip"
    if (DATA / NAME).exists():
        raw = (DATA / NAME).read_bytes()
    else:
        if not archive.exists():
            with urlopen(URL, timeout=120) as response:
                content = response.read()
            if not zipfile.is_zipfile(io.BytesIO(content)):
                raise ValueError("Use the manual download in README.md")
            archive.write_bytes(content)
        with zipfile.ZipFile(archive) as z:
            raw = z.read(NAME)
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("CSV bytes differ from the study version. See README.md")
    df = pd.read_csv(io.BytesIO(raw))
    x = df[[f"X{i}" for i in range(1,179)]].to_numpy(float)
    assert x.shape == (11500,178) and np.isfinite(x).all()
    ids = df.iloc[:,0]
    assert ids.is_unique and ids.str.fullmatch(r"X([1-9]|1[0-9]|2[0-3])\..+").all()
    groups = ids.str.split(".", n=1, regex=False).str[1]
    labels = df.y.groupby(groups).first()
    assert len(labels)==500 and groups.value_counts().eq(23).all()
    assert df.y.groupby(groups).nunique().eq(1).all()
    assert labels.value_counts().to_dict()==dict.fromkeys(range(1,6),100)
    return x, df.y.to_numpy(), groups, labels

def features(x):
    # Preserve amplitude differences while removing the offset and linear drift.
    z = signal.detrend(x, axis=1)
    v = np.var(z,axis=1)
    t = np.column_stack([v,np.ptp(z,axis=1),np.abs(np.diff(z)).mean(1),
                         stats.skew(z,axis=1),stats.kurtosis(z,axis=1)])
    f,p = signal.periodogram(z,FS,window="hann",detrend=False)
    band = np.column_stack([p[:,(f>=a)&(f<b)].sum(1) for a,b in
                            [(1,4),(4,8),(8,13),(13,30),(30,40)]])
    rel = band / band.sum(1,keepdims=True)
    # Four Haar levels. Repeat the last value for odd lengths.
    a = z
    energies = []
    for _ in range(4):
        if a.shape[1]%2:
            a = np.pad(a,((0,0),(0,1)),mode="edge")
        l,r = a[:,::2],a[:,1::2]
        energies.append(np.sum((l-r)**2/2,axis=1))
        a = (l+r)/np.sqrt(2)
    h = np.column_stack(energies+[np.sum(a*a,axis=1)])
    full = np.column_stack([t,rel,h/h.sum(1,keepdims=True)])
    assert np.isfinite(full).all()
    return z, {"Variance":t[:,:1],"Time":t,"Combined":full}

def score(y,p):
    tn,fp,fn,tp = confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(TN=tn,FP=fp,FN=fn,TP=tp,accuracy=(tn+tp)/len(y),
                precision=tp/max(1,tp+fp),recall=tp/(tp+fn),
                specificity=tn/(tn+fp),F1=2*tp/(2*tp+fp+fn))

def evaluate(sets,labels,groups,original):
    y = (original==1).astype(int)
    fold = np.zeros(len(y),int)
    for i,(_,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED).split(labels.index,labels),1):
        fold[groups.isin(labels.index[test])] = i
    assert np.bincount(fold).tolist()==[0]+[2300]*5
    out = pd.DataFrame(dict(group=groups,fold=fold,source_class=original,target=y))
    records = []
    for name,X in {"Always negative":None,**sets}.items():
        pred = np.zeros_like(y)
        for i in range(1,6):
            test = fold==i
            assert set(groups[test]).isdisjoint(groups[~test])
            if X is not None:
                model = RandomForestClassifier(n_estimators=150,min_samples_leaf=2,
                    class_weight="balanced",random_state=SEED,n_jobs=3)
                model.fit(X[~test],y[~test])
                pred[test] = model.predict(X[test])
            records.append(dict(model=name,fold=i,**score(y[test],pred[test])))
        records.append(dict(model=name,fold="All",**score(y,pred)))
        out[name] = pred
    out.to_csv(OUT/"predictions.csv",index=False)
    table = pd.DataFrame(records)
    table.to_csv(OUT/"metrics.csv",index=False)
    print(table.to_string(index=False))
    print(out.groupby("source_class").Combined.sum())
    return out

def plots(x,z,out):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes = plt.subplots(2,1,figsize=(8,3.6),sharex=True,sharey=True,layout="constrained")
    for ax,c,color in zip(axes,[4,1],["#137973","#b54426"]):
        i = np.flatnonzero(out.source_class==c)[0]
        time = np.arange(x.shape[1])/FS
        ax.plot(time,x[i],color="#9aaaba",lw=1.6,label="Original")
        ax.plot(time,z[i],color=color,lw=1.3,label="Detrended")
        ax.set_title(f"Class {c}   /   "+("Seizure" if c==1 else "Non-seizure")+f"   /   CSV row {i+1}",loc="left",fontsize=10)
        ax.set_ylabel("CSV units")
        ax.set_xlim(0,time[-1])
    axes[0].legend(ncol=2,frameon=False,loc="upper right")
    axes[1].set_xlabel("Time (s)")
    fig.savefig(OUT/"signals.png",dpi=200)
    fig,ax = plt.subplots(figsize=(8,3),layout="constrained")
    for key,col in zip(["Variance","Time","Combined"],["#8996aa","#ba5426","#00766e"]):
        vals = [score(d.target,d[key])["F1"] for _,d in out.groupby("fold")]
        ax.plot(range(1,6),vals,"o-",label=key,color=col,lw=2)
    ax.set(xticks=range(1,6),xlabel="Held-out fold",ylabel="Seizure F1")
    ax.grid(axis="y",alpha=.2)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=3,frameon=False)
    fig.savefig(OUT/"folds.png",dpi=200)
    plt.close("all")

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    x,original,groups,labels = load()
    z,sets = features(x)
    out = evaluate(sets,labels,groups,original)
    plots(x,z,out)
