from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,ConfusionMatrixDisplay,RocCurveDisplay
p=Path.cwd()
df=pd.read_csv(p/'diabetes.csv')
X=df.drop(columns='Outcome').copy(); y=df.Outcome
cols=['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
X[cols]=X[cols].replace(0,np.nan)
a,b,c,d=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
models={'Logistic Regression':make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000,random_state=42)), 'Random Forest':make_pipeline(SimpleImputer(strategy='median'),RandomForestClassifier(n_estimators=200,random_state=42))}
rows=[]; predictions=pd.DataFrame({'CSV row':b.index+2,'Actual':d.values}); fig,ax=plt.subplots()
for name,m in models.items():
 m.fit(a,c); pred=m.predict(b); prob=m.predict_proba(b)[:,1]; rows.append([name,accuracy_score(d,pred),precision_score(d,pred),recall_score(d,pred),f1_score(d,pred),roc_auc_score(d,prob)])
 predictions[name+' class']=pred; predictions[name+' score']=prob
 RocCurveDisplay.from_predictions(d,prob,name=name,ax=ax)
 ConfusionMatrixDisplay.from_predictions(d,pred); plt.title(name+' — test set'); plt.tight_layout(); plt.savefig(p/('Confusion_'+name.replace(' ','_')+'.png'),dpi=180); plt.close()
ax.plot([0,1],[0,1],'--'); fig.tight_layout(); fig.savefig(p/'ROC_Curve.png',dpi=180); plt.close(fig)
metrics=pd.DataFrame(rows,columns=['Model','Accuracy','Precision','Recall','F1','ROC-AUC']); metrics.to_csv(p/'Model_Metrics.csv',index=False); predictions.to_csv(p/'Test_Predictions.csv',index=False)
metrics.set_index('Model').plot.bar(rot=0,ylim=(0,1)); plt.ylabel('Test score'); plt.tight_layout(); plt.savefig(p/'Model_Comparison.png',dpi=180); plt.close()
pd.Series(models['Random Forest'][-1].feature_importances_,index=X.columns).sort_values().plot.barh(); plt.xlabel('Impurity-based importance'); plt.tight_layout(); plt.savefig(p/'Feature_Importance.png',dpi=180); plt.close()
print(df.shape,y.value_counts().to_dict(),len(a),len(b),X.isna().sum().to_dict(),df.duplicated().sum()); print(metrics.to_string(index=False))
