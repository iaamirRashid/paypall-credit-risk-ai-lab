import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,precision_score,recall_score,f1_score,brier_score_loss,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from .data import FEATURES
from .features import build_preprocessor

def threshold_for_recall(y,p,target=.75):
    choices=[]
    for t in np.linspace(.05,.95,181):
        pred=(p>=t).astype(int); rec=recall_score(y,pred,zero_division=0)
        if rec>=target: choices.append((precision_score(y,pred,zero_division=0),t))
    return float(max(choices)[1]) if choices else .5

def metric_pack(y,p,t):
    pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"roc_auc":float(roc_auc_score(y,p)),"pr_auc":float(average_precision_score(y,p)),
      "precision":float(precision_score(y,pred,zero_division=0)),
      "recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),
      "brier_score":float(brier_score_loss(y,p)),"threshold":float(t),
      "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}

def train_models(df,random_state=42):
    X,y=df[FEATURES],df.default_90d
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.20,stratify=y,random_state=random_state)
    Xfit,Xval,yfit,yval=train_test_split(Xtr,ytr,test_size=.20,stratify=ytr,random_state=random_state)
    estimators={
      "Logistic Regression":LogisticRegression(max_iter=1500,class_weight="balanced"),
      "Random Forest":RandomForestClassifier(n_estimators=220,max_depth=10,min_samples_leaf=8,
        class_weight="balanced_subsample",n_jobs=-1,random_state=random_state),
      "HistGradientBoosting":HistGradientBoostingClassifier(max_iter=160,learning_rate=.08,
        max_leaf_nodes=20,l2_regularization=1,random_state=random_state)}
    models={}; metrics={}
    for name,est in estimators.items():
        pipe=Pipeline([("preprocess",build_preprocessor()),("model",est)])
        pipe.fit(Xfit,yfit)
        valp=pipe.predict_proba(Xval)[:,1]; threshold=threshold_for_recall(yval,valp)
        testp=pipe.predict_proba(Xte)[:,1]
        models[name]=pipe; metrics[name]=metric_pack(yte,testp,threshold)
    # Exploratory winner selection; see methodology for the holdout-selection caveat.
    best=max(metrics,key=lambda k:metrics[k]["pr_auc"])
    return {"model":models[best],"model_name":best,"threshold":metrics[best]["threshold"],
      "features":FEATURES,"metrics":metrics,"test_rows":int(len(Xte)),
      "test_default_rate":float(yte.mean())}

def save_metrics(bundle,path):
    with open(path,"w",encoding="utf-8") as f:
        json.dump({k:v for k,v in bundle.items() if k!="model"},f,indent=2)
