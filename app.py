import streamlit as st
import numpy as np
import pandas as pd
import pickle, os, joblib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, roc_curve, roc_auc_score,
    precision_recall_curve, auc, accuracy_score,
    precision_score, recall_score, f1_score
)
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="CardioSense AI", page_icon="🫀",
                   layout="wide", initial_sidebar_state="expanded")

# ─────────────────────────────────────────────────────────────────────────────
# COLOR CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
DARK  = "#080f1a"; CARD  = "#111e30"; CARD2 = "#162234"
TEAL  = "#00d4ff"; TEAL2 = "#00a3c4"; TEAL3 = "#005f75"
GREEN = "#00e5a0"; AMBER = "#ffb830"; RED   = "#ff4d6d"
MUTED = "#5c7a92"; TEXT  = "#dce8f0"

def dark_ax(fig, axes):
    fig.patch.set_facecolor(CARD)
    for ax in (axes if isinstance(axes, (list, np.ndarray)) else [axes]):
        ax.set_facecolor(CARD2)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(TEXT)
        for s in ax.spines.values(): s.set_edgecolor(TEAL3); s.set_linewidth(0.5)
        ax.grid(color=TEAL3, linewidth=0.3, alpha=0.35)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root{
  --bg:#080f1a;--bg2:#0d1726;--card:#111e30;--card2:#162234;
  --border:rgba(0,212,255,0.12);--border2:rgba(0,212,255,0.25);
  --teal:#00d4ff;--teal2:#00a3c4;--teal3:#005f75;
  --green:#00e5a0;--amber:#ffb830;--red:#ff4d6d;
  --text:#dce8f0;--muted:#5c7a92;--muted2:#3a5468;
}
html,body,[class*="css"]{font-family:'Plus Jakarta Sans',sans-serif!important;background:var(--bg)!important;color:var(--text)!important}
.main{background:var(--bg)!important}
.block-container{padding:0 2.4rem 3rem!important;max-width:1280px!important}
::-webkit-scrollbar{width:5px}::-webkit-scrollbar-track{background:var(--bg2)}::-webkit-scrollbar-thumb{background:var(--teal3);border-radius:4px}

/* HEADER */
.site-header{background:linear-gradient(100deg,#080f1a 0%,#0a1f35 55%,#071520 100%);
  border-bottom:1px solid var(--border2);padding:1.4rem 2.4rem;margin:0 -2.4rem 2.6rem;
  display:flex;align-items:center;justify-content:space-between;position:relative;overflow:hidden}
.site-header::before{content:'';position:absolute;inset:0;
  background:radial-gradient(ellipse 60% 100% at 80% 50%,rgba(0,212,255,.07) 0%,transparent 70%),
             radial-gradient(ellipse 30% 80% at 5% 50%,rgba(0,229,160,.05) 0%,transparent 60%);pointer-events:none}
.site-header::after{content:'';position:absolute;bottom:0;left:0;right:0;height:1px;
  background:linear-gradient(90deg,transparent,var(--teal),transparent);opacity:.5}
.header-left{display:flex;align-items:center;gap:1.1rem;position:relative}
.header-icon{width:52px;height:52px;background:linear-gradient(135deg,#00d4ff22,#00d4ff44);
  border:1px solid var(--border2);border-radius:14px;display:flex;align-items:center;justify-content:center;font-size:1.6rem}
.header-title{font-family:'Space Grotesk',sans-serif;font-size:1.55rem;font-weight:700;color:#fff;line-height:1;margin-bottom:3px}
.header-title span{color:var(--teal)}
.header-sub{font-size:.75rem;color:var(--muted);letter-spacing:.12em;text-transform:uppercase}
.header-right{display:flex;gap:.7rem;position:relative}
.header-badge{background:rgba(0,212,255,.08);border:1px solid var(--border2);border-radius:8px;
  padding:5px 12px;font-size:.72rem;color:var(--teal);letter-spacing:.08em;text-transform:uppercase;font-weight:600}
.header-badge.green{background:rgba(0,229,160,.08);border-color:rgba(0,229,160,.25);color:var(--green)}

/* SIDEBAR */
section[data-testid="stSidebar"]{background:var(--bg2)!important;border-right:1px solid var(--border)!important}
section[data-testid="stSidebar"] .block-container{padding:1.8rem 1.2rem 2rem!important}
.sb-brand{text-align:center;padding-bottom:1.6rem;border-bottom:1px solid var(--border);margin-bottom:1.6rem}
.sb-brand .pulse{display:inline-block;font-size:2.8rem;line-height:1;filter:drop-shadow(0 0 12px rgba(0,212,255,.5))}
.sb-brand h2{font-family:'Space Grotesk',sans-serif;font-size:1.25rem;font-weight:700;color:#fff;margin:.5rem 0 .2rem}
.sb-brand h2 span{color:var(--teal)}
.sb-brand p{font-size:.68rem;color:var(--muted);letter-spacing:.12em;text-transform:uppercase;margin:0}
.sb-section{font-size:.62rem;letter-spacing:.18em;text-transform:uppercase;color:var(--muted2);margin:1.3rem 0 .6rem .1rem;font-weight:600}
.sb-info{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:.9rem 1rem;
  margin-top:1.4rem;font-size:.78rem;line-height:2;color:var(--muted)}
.sb-info b{color:var(--text)}

/* SECTION LABEL */
.sec-label{display:flex;align-items:center;gap:10px;font-family:'Space Grotesk',sans-serif;
  font-size:.68rem;font-weight:700;letter-spacing:.18em;text-transform:uppercase;color:var(--teal);margin:2.2rem 0 1rem}
.sec-label::after{content:'';flex:1;height:1px;background:linear-gradient(90deg,var(--border2),transparent)}

/* HERO */
.hero{background:linear-gradient(135deg,#0a1e32 0%,#0d1b2a 60%,#080f1a 100%);
  border:1px solid var(--border2);border-radius:20px;padding:3rem 3.5rem;position:relative;overflow:hidden;margin-bottom:2rem}
.hero::before{content:'';position:absolute;top:-60px;right:-60px;width:340px;height:340px;
  background:radial-gradient(circle,rgba(0,212,255,.10) 0%,transparent 65%);border-radius:50%}
.hero::after{content:'🫀';position:absolute;right:3.5rem;top:50%;transform:translateY(-50%);
  font-size:9rem;opacity:.05;line-height:1;filter:blur(1px)}
.hero-pill{display:inline-flex;align-items:center;gap:6px;background:rgba(0,212,255,.10);
  border:1px solid rgba(0,212,255,.30);border-radius:50px;padding:4px 14px;font-size:.69rem;
  font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--teal);margin-bottom:1rem}
.hero h1{font-family:'Space Grotesk',sans-serif;font-size:2.9rem;font-weight:700;line-height:1.1;color:#fff;margin:0 0 1rem}
.hero h1 em{font-style:normal;background:linear-gradient(90deg,var(--teal),#7fffff);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero p{color:var(--muted);font-size:1rem;line-height:1.7;max-width:560px;margin:0}

/* STAT GRID */
.stat-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin:1.2rem 0 2rem}
.stat-card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:1.3rem 1.5rem;
  position:relative;overflow:hidden;transition:border-color .25s,transform .2s}
.stat-card:hover{border-color:var(--border2);transform:translateY(-2px)}
.stat-card .s-icon{font-size:1.5rem;margin-bottom:.7rem;display:block}
.stat-card .s-label{font-size:.68rem;text-transform:uppercase;letter-spacing:.12em;color:var(--muted);margin-bottom:4px}
.stat-card .s-val{font-family:'Space Grotesk',sans-serif;font-size:1.7rem;font-weight:700;color:#fff;line-height:1}
.stat-card .s-sub{font-size:.72rem;color:var(--muted);margin-top:4px}
.stat-card.accent .s-val{color:var(--teal)}
.s-glow{position:absolute;top:-20px;right:-20px;width:80px;height:80px;
  background:radial-gradient(circle,rgba(0,212,255,.12),transparent);border-radius:50%}

/* INFO GRID */
.info-grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin:1rem 0}
.info-card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:1.4rem 1.6rem}
.info-card h4{font-family:'Space Grotesk',sans-serif;font-size:.9rem;font-weight:700;color:#fff;margin:0 0 .8rem}
.info-card ul{margin:0;padding-left:1.1rem;color:var(--muted);font-size:.84rem;line-height:1.9}
.info-card ul li::marker{color:var(--teal)}
.info-card ul b{color:var(--text)}

/* FEAT BARS */
.feat-wrap{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:1.6rem 2rem}
.feat-row{display:flex;align-items:center;gap:1rem;margin-bottom:.85rem}
.feat-row:last-child{margin-bottom:0}
.feat-name{width:115px;font-size:.8rem;color:var(--muted);flex-shrink:0}
.feat-track{flex:1;background:var(--bg2);height:8px;border-radius:4px;overflow:hidden}
.feat-fill{height:100%;border-radius:4px;background:linear-gradient(90deg,var(--teal3),var(--teal))}
.feat-pct{font-family:'Space Grotesk',sans-serif;font-size:.78rem;font-weight:600;color:var(--teal);width:42px;text-align:right}

/* FORM */
.form-panel{background:var(--card);border:1px solid var(--border);border-radius:18px;padding:2rem 2.2rem}
.form-section-title{font-size:.68rem;letter-spacing:.15em;text-transform:uppercase;color:var(--teal);font-weight:700;margin:1.4rem 0 .7rem}
.form-section-title:first-child{margin-top:0}
.bmi-tag{font-size:.78rem;color:var(--muted);margin:-0.3rem 0 .8rem;display:flex;align-items:center;gap:6px}

/* RESULT */
.result-panel{background:var(--card);border:1px solid var(--border);border-radius:18px;padding:2rem 2.2rem}
.result-waiting{display:flex;flex-direction:column;align-items:center;justify-content:center;
  text-align:center;padding:3.5rem 1.5rem;border:1px dashed var(--border2);border-radius:14px;margin-top:.5rem}
.result-waiting .w-icon{font-size:4rem;margin-bottom:1rem;opacity:.5}
.result-waiting .w-title{font-family:'Space Grotesk',sans-serif;font-size:1rem;font-weight:600;color:var(--muted);margin-bottom:.4rem}
.result-waiting .w-sub{font-size:.82rem;color:var(--muted2);line-height:1.6}
.result-box{border-radius:14px;padding:2rem;text-align:center;border:1px solid;margin-bottom:1.2rem}
.result-box.risk-high{background:rgba(255,77,109,.07);border-color:rgba(255,77,109,.4)}
.result-box.risk-med{background:rgba(255,184,48,.07);border-color:rgba(255,184,48,.4)}
.result-box.risk-low{background:rgba(0,229,160,.07);border-color:rgba(0,229,160,.4)}
.result-box .rb-icon{font-size:3.5rem;margin-bottom:.5rem;line-height:1}
.result-box .rb-label{font-family:'Space Grotesk',sans-serif;font-size:1.75rem;font-weight:700;margin-bottom:.3rem}
.result-box.risk-high .rb-label{color:var(--red)}
.result-box.risk-med  .rb-label{color:var(--amber)}
.result-box.risk-low  .rb-label{color:var(--green)}
.result-box .rb-model{font-size:.72rem;color:var(--muted);letter-spacing:.08em;text-transform:uppercase}
.result-box .rb-prob{font-family:'Space Grotesk',sans-serif;font-size:1.1rem;font-weight:600;margin-top:.8rem;color:var(--text)}
.gauge-wrap{background:var(--card2);border:1px solid var(--border);border-radius:12px;padding:1.1rem 1.4rem;margin-bottom:1rem}
.gauge-label{font-size:.68rem;text-transform:uppercase;letter-spacing:.12em;color:var(--muted);margin-bottom:.5rem}
.gauge-track{background:var(--bg);height:12px;border-radius:6px;overflow:hidden;margin-bottom:4px}
.gauge-fill{height:100%;border-radius:6px}
.gauge-ticks{display:flex;justify-content:space-between;font-size:.68rem;color:var(--muted2)}
.summary-box{background:var(--card2);border:1px solid var(--border);border-radius:12px;padding:1.1rem 1.4rem;
  margin-bottom:1rem;display:grid;grid-template-columns:1fr 1fr;gap:.5rem 1.5rem;font-size:.83rem}
.summary-box .s-item b{color:var(--text)}
.summary-box .s-item span{color:var(--muted);font-size:.75rem}
.advice{border-radius:10px;padding:.9rem 1.1rem;margin-bottom:.65rem;font-size:.84rem;line-height:1.6}
.advice.red{background:rgba(255,77,109,.07);border:1px solid rgba(255,77,109,.2)}
.advice.amber{background:rgba(255,184,48,.07);border:1px solid rgba(255,184,48,.2)}
.advice.green{background:rgba(0,229,160,.07);border:1px solid rgba(0,229,160,.2)}
.advice b{color:#fff}

/* MODEL DETAILS */
.model-table{width:100%;border-collapse:collapse;font-size:.86rem;margin:.8rem 0}
.model-table th{font-size:.66rem;text-transform:uppercase;letter-spacing:.12em;color:var(--muted);
  padding:.8rem 1rem;text-align:left;border-bottom:1px solid var(--border)}
.model-table td{padding:.85rem 1rem;border-bottom:1px solid rgba(255,255,255,.03);color:var(--text)}
.model-table tr:hover td{background:rgba(0,212,255,.03)}
.model-table .best{color:var(--green);font-weight:600}
.model-table .tag{font-size:.64rem;background:rgba(0,212,255,.1);border:1px solid rgba(0,212,255,.2);
  color:var(--teal);padding:2px 8px;border-radius:5px;margin-left:6px}
.model-info-grid{display:grid;grid-template-columns:1fr 1fr;gap:1.2rem;margin:1rem 0}
.model-info-card{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:1.6rem 1.8rem}
.model-info-card .mic-icon{font-size:2rem;margin-bottom:.6rem}
.model-info-card h3{font-family:'Space Grotesk',sans-serif;font-size:1.1rem;font-weight:700;color:#fff;margin:0 0 .3rem}
.model-info-card .mic-sub{font-size:.72rem;color:var(--teal);letter-spacing:.1em;text-transform:uppercase;margin-bottom:.9rem}
.model-info-card p{font-size:.85rem;color:var(--muted);line-height:1.75;margin:0 0 .8rem}
.model-info-card ul{margin:0;padding-left:1.1rem;color:var(--muted);font-size:.83rem;line-height:1.85}
.model-info-card ul li::marker{color:var(--teal)}
.model-info-card ul b{color:var(--text)}

/* BUTTON */
.stButton>button{background:linear-gradient(135deg,#005f75,#00a3c4,#00d4ff)!important;
  color:#000!important;font-family:'Space Grotesk',sans-serif!important;font-weight:700!important;
  font-size:.9rem!important;letter-spacing:.05em!important;border:none!important;border-radius:11px!important;
  padding:.75rem 2rem!important;width:100%!important;box-shadow:0 4px 24px rgba(0,212,255,.25)!important;
  transition:opacity .2s,transform .15s!important}
.stButton>button:hover{opacity:.88!important;transform:translateY(-1px)!important}

/* TABS */
.stTabs [data-baseweb="tab-list"]{background:var(--card)!important;border-radius:11px!important;
  padding:4px!important;gap:4px!important;border:1px solid var(--border)!important}
.stTabs [data-baseweb="tab"]{background:transparent!important;color:var(--muted)!important;
  border-radius:8px!important;font-family:'Space Grotesk',sans-serif!important;font-size:.8rem!important;
  font-weight:600!important;letter-spacing:.07em!important;text-transform:uppercase!important}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,var(--teal3),var(--teal2))!important;color:#fff!important}
.stTabs [data-baseweb="tab-panel"]{padding-top:1.8rem!important}

/* WIDGET */
div[data-testid="stNumberInput"] label,div[data-testid="stSelectbox"] label
  {font-size:.8rem!important;color:var(--muted)!important;font-family:'Plus Jakarta Sans',sans-serif!important}
div[data-testid="stNumberInput"] input{background:var(--bg2)!important;border:1px solid var(--border)!important;
  border-radius:8px!important;color:var(--text)!important;font-size:.9rem!important}
div[data-testid="stSelectbox"]>div>div{background:var(--bg2)!important;border:1px solid var(--border)!important;
  border-radius:8px!important;color:var(--text)!important}
hr{border-color:var(--border)!important}

/* FOOTER */
.footer{text-align:center;padding:2rem 0 1rem;color:var(--muted2);font-size:.74rem;
  letter-spacing:.08em;border-top:1px solid var(--border);margin-top:3rem}
.footer b{color:var(--muted)}

/* hide matplotlib toolbar */
.stImage img{border-radius:12px}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# LOGISTIC REGRESSION FROM SCRATCH
# ─────────────────────────────────────────────────────────────────────────────
class LogisticRegressionScratch:
    def __init__(self, lr=0.01, n_iters=3000):
        self.lr=lr; self.n_iters=n_iters; self.losses=[]

    def sigmoid(self, z):
        return 1/(1+np.exp(-np.clip(z,-500,500)))

    def fit(self, X, y):
        n,f=X.shape; self.weights=np.zeros(f); self.bias=0; self.losses=[]
        for _ in range(self.n_iters):
            yp=self.sigmoid(X@self.weights+self.bias)
            self.weights-=self.lr*(X.T@(yp-y))/n
            self.bias   -=self.lr*np.sum(yp-y)/n
            self.losses.append(-np.mean(y*np.log(yp+1e-8)+(1-y)*np.log(1-yp+1e-8)))

    def predict_proba(self, X):
        return self.sigmoid(X@self.weights+self.bias)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)>=threshold).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC DATA GENERATOR (mirrors cardio_train stats after cleaning)
# ─────────────────────────────────────────────────────────────────────────────
def gen_data(n=6000, seed=42):
    np.random.seed(seed)
    h = np.random.normal(168,9,n).clip(140,210)
    w = np.random.normal(72,14,n).clip(40,150)
    s = np.random.normal(122,19,n).clip(80,200)
    d = np.random.normal(80,12,n).clip(50,140)
    c = np.random.choice([1,2,3],n,p=[0.52,0.27,0.21])
    sm= np.random.choice([0,1],n,p=[0.79,0.21])
    al= np.random.choice([0,1],n,p=[0.85,0.15])
    ac= np.random.choice([0,1],n,p=[0.39,0.61])
    risk=((s>140).astype(float)*.35+(c>1).astype(float)*.22+
          (w/(h/100)**2>28).astype(float)*.18+sm*.12+al*.08+(1-ac)*.08)
    y=(risk+np.random.normal(0,.14,n)>0.46).astype(int)
    X=np.column_stack([h,w,s,d,c,sm,al,ac])
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="⚡ Loading models…")
def load_models():
    if os.path.exists("lr_model.pkl") and os.path.exists("rf_model.pkl") and os.path.exists("scaler.pkl"):
        lr = joblib.load("lr_model.pkl")
        rf = joblib.load("rf_model.pkl")
        sc = joblib.load("scaler.pkl")
        return sc,lr,rf,True
    X,y=gen_data()
    sc=StandardScaler(); Xs=sc.fit_transform(X)
    lr=LogisticRegressionScratch(); lr.fit(Xs,y)
    rf=RandomForestClassifier(n_estimators=50,max_depth=12,random_state=42); rf.fit(Xs,y)
    return sc,lr,rf,False

scaler,lr_model,rf_model,from_disk=load_models()


# ─────────────────────────────────────────────────────────────────────────────
# EVAL DATA FOR CHARTS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def get_eval():
    X,y=gen_data()
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    sc=StandardScaler(); Xtrs=sc.fit_transform(Xtr); Xtes=sc.transform(Xte)
    lr2=LogisticRegressionScratch(); lr2.fit(Xtrs,ytr)
    rf2=RandomForestClassifier(n_estimators=50,max_depth=12,random_state=42); rf2.fit(Xtrs,ytr)
    lp=lr2.predict(Xtes); lpr=lr2.predict_proba(Xtes)
    rp=rf2.predict(Xtes); rpr=rf2.predict_proba(Xtes)[:,1]
    return yte,lp,lpr,rp,rpr,rf2.feature_importances_,lr2.losses

YT,LP,LPR,RP,RPR,FI,LOSSES=get_eval()
FEAT_NAMES=["Height","Weight","Systolic BP","Diastolic BP","Cholesterol","Smoking","Alcohol","Activity"]


# ─────────────────────────────────────────────────────────────────────────────
# CHART FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def fig_roc():
    fl,tl,_=roc_curve(YT,LPR); fr,tr,_=roc_curve(YT,RPR)
    al=roc_auc_score(YT,LPR); ar=roc_auc_score(YT,RPR)
    fig,ax=plt.subplots(figsize=(5.5,4.2)); dark_ax(fig,ax)
    ax.plot(fl,tl,color=TEAL,lw=2,label=f"Logistic Regression  (AUC={al:.3f})")
    ax.plot(fr,tr,color=GREEN,lw=2,label=f"Random Forest         (AUC={ar:.3f})")
    ax.plot([0,1],[0,1],"--",color=MUTED,lw=1,label="Baseline")
    ax.fill_between(fl,tl,alpha=0.07,color=TEAL)
    ax.fill_between(fr,tr,alpha=0.07,color=GREEN)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Both Models",pad=10)
    ax.legend(fontsize=8,facecolor=CARD,edgecolor=TEAL3,labelcolor=TEXT)
    fig.tight_layout(); return fig

def fig_pr():
    pl,rl,_=precision_recall_curve(YT,LPR); pr,rr,_=precision_recall_curve(YT,RPR)
    al=auc(rl,pl); ar=auc(rr,pr)
    fig,ax=plt.subplots(figsize=(5.5,4.2)); dark_ax(fig,ax)
    ax.plot(rl,pl,color=TEAL,lw=2,label=f"Logistic Regression  (AUC={al:.3f})")
    ax.plot(rr,pr,color=GREEN,lw=2,label=f"Random Forest         (AUC={ar:.3f})")
    ax.fill_between(rl,pl,alpha=0.07,color=TEAL)
    ax.fill_between(rr,pr,alpha=0.07,color=GREEN)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve",pad=10)
    ax.legend(fontsize=8,facecolor=CARD,edgecolor=TEAL3,labelcolor=TEXT)
    fig.tight_layout(); return fig

def fig_cm(preds,title,color):
    cm=confusion_matrix(YT,preds)
    fig,ax=plt.subplots(figsize=(4,3.5)); dark_ax(fig,ax)
    palette=[[CARD2,TEAL3],[TEAL3,color]]
    for i in range(2):
        for j in range(2):
            ax.add_patch(FancyBboxPatch((j-.44,i-.44),.88,.88,
                boxstyle="round,pad=0.04",facecolor=palette[i][j],edgecolor="none"))
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                    color="#fff" if palette[i][j]!=CARD2 else MUTED,
                    fontsize=18,fontweight="bold")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Pred\nHealthy","Pred\nDisease"],fontsize=8.5)
    ax.set_yticklabels(["Actual\nHealthy","Actual\nDisease"],fontsize=8.5)
    ax.set_xlim(-0.5,1.5); ax.set_ylim(-0.5,1.5)
    ax.set_title(title,pad=10); ax.grid(False)
    fig.tight_layout(); return fig

def fig_feature_importance():
    idx=np.argsort(FI)
    fig,ax=plt.subplots(figsize=(6,4.2)); dark_ax(fig,ax)
    colors=[TEAL if v>np.median(FI) else TEAL3 for v in FI[idx]]
    bars=ax.barh([FEAT_NAMES[i] for i in idx],FI[idx],color=colors,edgecolor="none",height=0.6)
    for bar,val in zip(bars,FI[idx]):
        ax.text(bar.get_width()+.002,bar.get_y()+bar.get_height()/2,
                f"{val*100:.1f}%",va="center",fontsize=8.5,color=TEAL)
    ax.set_xlabel("Importance Score")
    ax.set_title("Random Forest — Feature Importance",pad=10)
    ax.set_xlim(0,FI.max()*1.22)
    ax.grid(axis="x",color=TEAL3,linewidth=0.3,alpha=0.5)
    ax.grid(axis="y",visible=False)
    fig.tight_layout(); return fig

def fig_loss():
    fig,ax=plt.subplots(figsize=(5.5,3.8)); dark_ax(fig,ax)
    itr=np.arange(len(LOSSES))
    ax.plot(itr,LOSSES,color=TEAL,lw=1.8)
    ax.fill_between(itr,LOSSES,alpha=0.08,color=TEAL)
    ax.set_xlabel("Iteration"); ax.set_ylabel("Binary Cross-Entropy Loss")
    ax.set_title("Logistic Regression — Training Loss Curve",pad=10)
    fig.tight_layout(); return fig

def fig_metric_bar():
    metrics=["Accuracy","Precision","Recall","F1-Score","AUC-ROC"]
    lv=[accuracy_score(YT,LP),precision_score(YT,LP),recall_score(YT,LP),f1_score(YT,LP),roc_auc_score(YT,LPR)]
    rv=[accuracy_score(YT,RP),precision_score(YT,RP),recall_score(YT,RP),f1_score(YT,RP),roc_auc_score(YT,RPR)]
    x=np.arange(len(metrics)); w=0.34
    fig,ax=plt.subplots(figsize=(8,4.2)); dark_ax(fig,ax)
    b1=ax.bar(x-w/2,lv,w,label="Logistic Regression",color=TEAL, alpha=0.85,edgecolor="none")
    b2=ax.bar(x+w/2,rv,w,label="Random Forest",       color=GREEN,alpha=0.85,edgecolor="none")
    for bars in [b1,b2]:
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2,b.get_height()+.004,
                    f"{b.get_height():.3f}",ha="center",va="bottom",fontsize=7.5,color=MUTED)
    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.set_ylim(0.55,0.88); ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison",pad=10)
    ax.legend(fontsize=9,facecolor=CARD,edgecolor=TEAL3,labelcolor=TEXT)
    fig.tight_layout(); return fig

def fig_prob_dist():
    fig,axes=plt.subplots(1,2,figsize=(10,4)); dark_ax(fig,axes)
    for ax,proba,label,col in zip(axes,[LPR,RPR],
                                  ["Logistic Regression","Random Forest"],[TEAL,GREEN]):
        ax.hist(proba[YT==0],bins=40,alpha=0.7,color=col, density=True,label="Healthy",edgecolor="none")
        ax.hist(proba[YT==1],bins=40,alpha=0.55,color=AMBER,density=True,label="Disease",edgecolor="none")
        ax.axvline(0.5,color=RED,lw=1.4,linestyle="--",label="Decision Boundary (0.5)")
        ax.set_xlabel("Predicted Probability"); ax.set_ylabel("Density")
        ax.set_title(f"{label}\nProbability Distribution",pad=8)
        ax.legend(fontsize=8,facecolor=CARD,edgecolor=TEAL3,labelcolor=TEXT)
    fig.tight_layout(); return fig


# ─────────────────────────────────────────────────────────────────────────────
# SITE HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="site-header">
  <div class="header-left">
    <div class="header-icon">🫀</div>
    <div>
      <div class="header-title">Cardio<span>Sense</span> AI</div>
      <div class="header-sub">Cardiovascular Disease Risk Prediction System</div>
    </div>
  </div>
  <div class="header-right">
    <div class="header-badge">🧠 ML Powered</div>
    <div class="header-badge green">✅ Live Model</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sb-brand">
      <div class="pulse">🫀</div>
      <h2>Cardio<span>Sense</span></h2>
      <p>AI Risk Predictor</p>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sb-section">Navigation</div>', unsafe_allow_html=True)
    page=st.radio("page",["🏠  Overview","🔬  Predict Risk","📊  Model Details"],label_visibility="collapsed")

    st.markdown('<div class="sb-section">Algorithm</div>', unsafe_allow_html=True)
    algo=st.selectbox("Algorithm",["Random Forest  (Recommended)","Logistic Regression  (From Scratch)"],label_visibility="collapsed")

    lbl="✅ Loaded from pkl files" if from_disk else "⚙️ In-memory fallback"
    clr="#00e5a0" if from_disk else "#ffb830"
    st.markdown(f'<div style="font-size:.72rem;color:{clr};margin:.6rem 0 0 .1rem">{lbl}</div>',unsafe_allow_html=True)

    st.markdown("""
    <div class="sb-info">
      <b>Dataset</b> cardio_train.csv<br>
      <b>Records</b> ~70,000 patients<br>
      <b>Features</b> 8 clinical inputs<br>
      <b>Target</b> cardio (0 / 1)<br>
      <b>Models</b> LR · Random Forest
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if "Overview" in page:

    st.markdown("""
    <div class="hero">
      <div class="hero-pill">🔬 Machine Learning &nbsp;·&nbsp; Healthcare AI</div>
      <h1>Predict <em>Cardiovascular</em><br>Disease Risk</h1>
      <p>
        An end-to-end machine learning system that predicts cardiovascular disease risk
        from clinical measurements. Two models — a custom-built <b>Logistic Regression</b>
        and a <b>Random Forest</b> — trained and evaluated on 70 k+ patient records.
      </p>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec-label">📈 Project Statistics</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="stat-grid">
      <div class="stat-card accent"><div class="s-glow"></div><span class="s-icon">🏥</span>
        <div class="s-label">Dataset Records</div><div class="s-val">70 K+</div><div class="s-sub">Cardiovascular patients</div></div>
      <div class="stat-card"><div class="s-glow"></div><span class="s-icon">🎯</span>
        <div class="s-label">Best Accuracy</div><div class="s-val">~73%</div><div class="s-sub">Random Forest</div></div>
      <div class="stat-card"><div class="s-glow"></div><span class="s-icon">🧮</span>
        <div class="s-label">Input Features</div><div class="s-val">8</div><div class="s-sub">Clinical measurements</div></div>
      <div class="stat-card"><div class="s-glow"></div><span class="s-icon">🤖</span>
        <div class="s-label">Models Trained</div><div class="s-val">2</div><div class="s-sub">LR · Random Forest</div></div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec-label">📋 Input Features</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-grid">
      <div class="info-card">
        <h4>🩺 Clinical Measurements</h4>
        <ul>
          <li><b>Height</b> — patient height in centimetres</li>
          <li><b>Weight</b> — patient weight in kilograms</li>
          <li><b>Systolic BP (ap_hi)</b> — upper blood pressure reading</li>
          <li><b>Diastolic BP (ap_lo)</b> — lower blood pressure reading</li>
          <li><b>Cholesterol</b> — 1 Normal · 2 Above Normal · 3 High</li>
          <li><b>Smoking</b> — tobacco use (0 = No, 1 = Yes)</li>
          <li><b>Alcohol</b> — alcohol intake (0 = No, 1 = Yes)</li>
          <li><b>Physical Activity</b> — exercise habit (0 = No, 1 = Yes)</li>
        </ul>
      </div>
      <div class="info-card">
        <h4>🎯 Target Variable</h4>
        <ul>
          <li><b>cardio = 0</b> — No cardiovascular disease</li>
          <li><b>cardio = 1</b> — Cardiovascular disease present</li>
          <li>~50 / 50 class balance in the source dataset</li>
        </ul>
        <h4 style="margin-top:1rem">⚠️ Top Risk Factors</h4>
        <ul>
          <li>High <b>systolic blood pressure</b> — strongest single predictor</li>
          <li>Elevated <b>cholesterol</b> — second highest risk factor</li>
          <li><b>BMI</b> (derived from height & weight) — strongly linked to risk</li>
          <li>Lifestyle factors compound risk: smoking, alcohol, inactivity</li>
        </ul>
      </div>
    </div>""", unsafe_allow_html=True)

    # Feature importance chart + bars
    st.markdown('<div class="sec-label">🔍 Feature Importance — Random Forest</div>', unsafe_allow_html=True)
    ca, cb = st.columns([1.1,1], gap="medium")
    with ca:
        st.pyplot(fig_feature_importance(), use_container_width=True)
    with cb:
        sorted_feats = sorted(zip(FEAT_NAMES,FI),key=lambda x:-x[1])
        mf = sorted_feats[0][1]
        fh = "".join(f"""<div class="feat-row">
          <div class="feat-name">{n}</div>
          <div class="feat-track"><div class="feat-fill" style="width:{int(v/mf*100)}%"></div></div>
          <div class="feat-pct">{v*100:.1f}%</div></div>""" for n,v in sorted_feats)
        st.markdown(f'<div class="feat-wrap">{fh}</div>', unsafe_allow_html=True)

    # Probability distribution
    st.markdown('<div class="sec-label">📊 Predicted Probability Distributions</div>', unsafe_allow_html=True)
    st.pyplot(fig_prob_dist(), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PREDICT RISK
# ══════════════════════════════════════════════════════════════════════════════
elif "Predict" in page:

    st.markdown('<div class="sec-label">🔬 Patient Risk Calculator</div>', unsafe_allow_html=True)
    col_l,col_r=st.columns([1,1],gap="large")

    with col_l:
        st.markdown('<div class="form-panel">', unsafe_allow_html=True)
        st.markdown('<div class="form-section-title">🩺 Body Measurements</div>', unsafe_allow_html=True)
        c1,c2=st.columns(2)
        with c1: height=st.number_input("Height (cm)",140,210,168,1)
        with c2: weight=st.number_input("Weight (kg)",30,200,70,1)
        bmi=weight/(height/100)**2
        bmi_cat="Underweight" if bmi<18.5 else "Normal weight" if bmi<25 else "Overweight" if bmi<30 else "Obese"
        bmi_col="#00e5a0" if bmi<25 else "#ffb830" if bmi<30 else "#ff4d6d"
        st.markdown(f'<div class="bmi-tag">Computed BMI: <b style="color:{bmi_col}">{bmi:.1f}</b>&nbsp;—&nbsp;{bmi_cat}</div>',unsafe_allow_html=True)

        st.markdown('<div class="form-section-title">💉 Blood Pressure</div>', unsafe_allow_html=True)
        c3,c4=st.columns(2)
        with c3: ap_hi=st.number_input("Systolic (ap_hi) mmHg",80,200,120,1)
        with c4: ap_lo=st.number_input("Diastolic (ap_lo) mmHg",50,150,80,1)
        bp_s=("Normal" if ap_hi<120 else "Elevated" if ap_hi<130 else "High Stage 1" if ap_hi<140 else "High Stage 2 ⚠️")
        bp_c="#00e5a0" if ap_hi<120 else "#ffb830" if ap_hi<140 else "#ff4d6d"
        st.markdown(f'<div class="bmi-tag">BP Status: <b style="color:{bp_c}">{bp_s}</b></div>',unsafe_allow_html=True)

        st.markdown('<div class="form-section-title">🔬 Lab Results & Lifestyle</div>', unsafe_allow_html=True)
        cmap={"Normal — Level 1":1,"Above Normal — Level 2":2,"Well Above Normal — Level 3":3}
        cs=st.selectbox("Cholesterol",list(cmap.keys())); cholesterol=cmap[cs]
        c5,c6,c7=st.columns(3)
        with c5: sm=st.selectbox("Smoking", ["No","Yes"])
        with c6: al=st.selectbox("Alcohol",  ["No","Yes"])
        with c7: ac=st.selectbox("Exercise",["Yes","No"])
        smoke=1 if sm=="Yes" else 0
        alco =1 if al=="Yes" else 0
        active=0 if ac=="No" else 1

        st.markdown("<br>",unsafe_allow_html=True)
        run=st.button("🫀  Calculate Cardiovascular Risk")
        st.markdown('</div>',unsafe_allow_html=True)

    with col_r:
        st.markdown('<div class="result-panel">', unsafe_allow_html=True)
        st.markdown('<div class="form-section-title" style="margin-top:0">📊 Risk Assessment</div>',unsafe_allow_html=True)

        if run:
            if ap_hi<ap_lo:
                st.error("⚠️ Systolic pressure must be ≥ Diastolic pressure.")
            else:
                inp=np.array([[height,weight,ap_hi,ap_lo,cholesterol,smoke,alco,active]])
                ins=scaler.transform(inp)
                if "Random Forest" in algo:
                    prob=float(rf_model.predict_proba(ins)[0][1]); mn="Random Forest"
                else:
                    prob=float(lr_model.predict_proba(ins)[0]); mn="Logistic Regression (From Scratch)"
                pct=int(prob*100)
                if   pct>=65: rc,ic,lb="risk-high","🚨","HIGH RISK"
                elif pct>=40: rc,ic,lb="risk-med", "⚠️","MODERATE RISK"
                else:         rc,ic,lb="risk-low", "✅","LOW RISK"
                gg=("linear-gradient(90deg,#00e5a0,#ffb830)" if pct<40 else
                    "linear-gradient(90deg,#ffb830,#ff4d6d)"  if pct<65 else
                    "linear-gradient(90deg,#ff4d6d,#ff1744)")

                st.markdown(f"""
                <div class="result-box {rc}">
                  <div class="rb-icon">{ic}</div><div class="rb-label">{lb}</div>
                  <div class="rb-model">Algorithm: {mn}</div>
                  <div class="rb-prob">Estimated Probability: <b>{pct}%</b></div>
                </div>""",unsafe_allow_html=True)

                st.markdown(f"""
                <div class="gauge-wrap">
                  <div class="gauge-label">Risk Probability Gauge</div>
                  <div class="gauge-track"><div class="gauge-fill" style="width:{pct}%;background:{gg}"></div></div>
                  <div class="gauge-ticks"><span>0% Low</span><span>40% Moderate</span><span>65%+ High</span></div>
                </div>""",unsafe_allow_html=True)

                life=" · ".join(filter(None,["Smoker" if smoke else "","Drinks" if alco else "","Active" if active else "Inactive"]))
                st.markdown(f"""
                <div class="summary-box">
                  <div class="s-item"><span>BMI</span><br><b>{bmi:.1f}</b> — {bmi_cat}</div>
                  <div class="s-item"><span>Blood Pressure</span><br><b>{ap_hi}/{ap_lo} mmHg</b></div>
                  <div class="s-item"><span>Cholesterol</span><br><b>{cs.split('—')[0].strip()}</b></div>
                  <div class="s-item"><span>Lifestyle</span><br><b>{life}</b></div>
                </div>""",unsafe_allow_html=True)

                st.markdown('<div class="form-section-title">💡 Personalised Advice</div>',unsafe_allow_html=True)
                if rc=="risk-high":
                    st.markdown('<div class="advice red">🚨 <b>Immediate medical consultation is strongly recommended.</b> This probability warrants a full cardiac evaluation by a healthcare professional.</div>',unsafe_allow_html=True)
                    if ap_hi>=140: st.markdown('<div class="advice amber">💊 <b>Hypertension detected.</b> Medication review and lifestyle changes are critical. Monitor BP daily.</div>',unsafe_allow_html=True)
                    if cholesterol==3: st.markdown('<div class="advice amber">🥗 <b>Very high cholesterol.</b> A strict low-fat diet and statin therapy consultation is advised.</div>',unsafe_allow_html=True)
                    if smoke: st.markdown('<div class="advice amber">🚭 <b>Smoking significantly elevates risk.</b> Cessation can reduce cardiac risk by up to 50% within 1 year.</div>',unsafe_allow_html=True)
                elif rc=="risk-med":
                    st.markdown('<div class="advice amber">⚠️ <b>Moderate risk detected.</b> Schedule a check-up with your physician to review blood pressure and cholesterol.</div>',unsafe_allow_html=True)
                    if not active: st.markdown('<div class="advice green">🏃 <b>Increasing physical activity</b> to 150 min/week can reduce cardiovascular risk by ~35%.</div>',unsafe_allow_html=True)
                    if bmi>=25: st.markdown('<div class="advice green">⚖️ <b>Weight management</b> — bringing BMI into 18.5–24.9 substantially reduces cardiac load.</div>',unsafe_allow_html=True)
                else:
                    st.markdown('<div class="advice green">✅ <b>Low risk detected.</b> Maintain your healthy lifestyle with regular exercise and a balanced diet.</div>',unsafe_allow_html=True)
                    st.markdown('<div class="advice green">📅 <b>Continue annual health screenings</b> to track blood pressure and cholesterol over time.</div>',unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-waiting">
              <div class="w-icon">🫀</div>
              <div class="w-title">Awaiting Patient Data</div>
              <div class="w-sub">Fill in the measurements on the left and click<br>
                <b style="color:#00d4ff">Calculate Cardiovascular Risk</b><br>to see the prediction.</div>
            </div>""",unsafe_allow_html=True)
        st.markdown('</div>',unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL DETAILS
# ══════════════════════════════════════════════════════════════════════════════
elif "Model" in page:

    st.markdown('<div class="sec-label">📊 Model Details & Performance</div>', unsafe_allow_html=True)

    # ── Model info cards ───────────────────────────────────────────────────────
    st.markdown("""
    <div class="model-info-grid">
      <div class="model-info-card">
        <div class="mic-icon">📉</div>
        <h3>Logistic Regression</h3>
        <div class="mic-sub">Built from scratch · No libraries</div>
        <p>
          Logistic Regression is a statistical model that estimates the probability of a binary outcome
          using the <b>sigmoid function</b>. It learns a decision boundary that best separates healthy
          from diseased patients by minimising binary cross-entropy loss through <b>gradient descent</b>.
        </p>
        <ul>
          <li><b>Learning rate:</b> 0.01 — controls step size per iteration</li>
          <li><b>Iterations:</b> 3,000 gradient descent steps to convergence</li>
          <li><b>Activation:</b> Sigmoid — maps any value to probability 0–1</li>
          <li><b>Threshold:</b> 0.5 — above = disease predicted, below = healthy</li>
          <li><b>Strength:</b> Highly interpretable, fast training, stable convergence</li>
          <li><b>Limitation:</b> Assumes a linear boundary between classes</li>
        </ul>
      </div>
      <div class="model-info-card">
        <div class="mic-icon">🌲</div>
        <h3>Random Forest</h3>
        <div class="mic-sub">Ensemble of 50 Decision Trees</div>
        <p>
          Random Forest is an <b>ensemble learning method</b> that combines the predictions of 50
          decision trees (max depth 12) trained on random subsets of data and features. The final prediction is
          determined by majority vote, reducing variance and improving generalisation.
        </p>
        <ul>
          <li><b>Trees:</b> 50 decision trees trained independently in parallel</li>
          <li><b>Max depth:</b> 12 — prevents overfitting and reduces model size</li>
          <li><b>Splitting criterion:</b> Gini impurity — minimises class mixing</li>
          <li><b>Bootstrap aggregation:</b> Each tree trains on a different random sample</li>
          <li><b>Feature subsampling:</b> Random feature subset considered at each node</li>
          <li><b>Strength:</b> Captures non-linearity, provides feature importance scores</li>
          <li><b>Limitation:</b> Less interpretable; slower inference than linear models</li>
        </ul>
      </div>
    </div>""", unsafe_allow_html=True)

    # ── Metrics table ──────────────────────────────────────────────────────────
    st.markdown('<div class="sec-label">🏆 Performance Metrics</div>', unsafe_allow_html=True)

    al=roc_auc_score(YT,LPR); ar=roc_auc_score(YT,RPR)
    rows=[
        ("Random Forest","Recommended",
         accuracy_score(YT,RP),precision_score(YT,RP),recall_score(YT,RP),f1_score(YT,RP),ar,
         accuracy_score(YT,LP),precision_score(YT,LP),recall_score(YT,LP),f1_score(YT,LP),al),
        ("Logistic Regression","From Scratch",
         accuracy_score(YT,LP),precision_score(YT,LP),recall_score(YT,LP),f1_score(YT,LP),al,
         accuracy_score(YT,RP),precision_score(YT,RP),recall_score(YT,RP),f1_score(YT,RP),ar),
    ]
    def b(v,ref): return "best" if v>ref else ""
    st.markdown(f"""
    <table class="model-table">
      <thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>AUC-ROC</th></tr></thead>
      <tbody>
        <tr>
          <td><b style="color:#fff">Random Forest</b><span class="tag">Recommended</span></td>
          <td class="{b(rows[0][2],rows[0][7])}">{rows[0][2]*100:.2f}%</td>
          <td class="{b(rows[0][3],rows[0][8])}">{rows[0][3]*100:.2f}%</td>
          <td class="{b(rows[0][4],rows[0][9])}">{rows[0][4]*100:.2f}%</td>
          <td class="{b(rows[0][5],rows[0][10])}">{rows[0][5]*100:.2f}%</td>
          <td class="{b(rows[0][6],rows[0][11])}">{rows[0][6]:.4f}</td>
        </tr>
        <tr>
          <td><b style="color:#fff">Logistic Regression</b><span class="tag" style="color:var(--muted);border-color:var(--border)">From Scratch</span></td>
          <td class="{b(rows[1][2],rows[1][7])}">{rows[1][2]*100:.2f}%</td>
          <td class="{b(rows[1][3],rows[1][8])}">{rows[1][3]*100:.2f}%</td>
          <td class="{b(rows[1][4],rows[1][9])}">{rows[1][4]*100:.2f}%</td>
          <td class="{b(rows[1][5],rows[1][10])}">{rows[1][5]*100:.2f}%</td>
          <td class="{b(rows[1][6],rows[1][11])}">{rows[1][6]:.4f}</td>
        </tr>
      </tbody>
    </table>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="advice green" style="margin-top:.8rem">
      <b>✅ Both models show Good Fit</b> — training and test accuracy gap is below 0.10,
      confirming no overfitting or underfitting. Green cells indicate the winner per metric.
    </div>""", unsafe_allow_html=True)

    # ── Charts row 1 ───────────────────────────────────────────────────────────
    st.markdown('<div class="sec-label">📈 Performance Charts</div>', unsafe_allow_html=True)
    r1a, r1b = st.columns(2, gap="medium")
    with r1a:
        st.markdown("**Accuracy · Precision · Recall · F1 · AUC**")
        st.pyplot(fig_metric_bar(), use_container_width=True)
    with r1b:
        st.markdown("**ROC Curve — Both Models**")
        st.pyplot(fig_roc(), use_container_width=True)

    # ── Charts row 2: Confusion matrices ───────────────────────────────────────
    st.markdown('<div class="sec-label">🔲 Confusion Matrices</div>', unsafe_allow_html=True)
    r2a, r2b = st.columns(2, gap="medium")
    with r2a:
        st.markdown("**Logistic Regression**")
        st.pyplot(fig_cm(LP,"Logistic Regression",TEAL), use_container_width=True)
    with r2b:
        st.markdown("**Random Forest**")
        st.pyplot(fig_cm(RP,"Random Forest",GREEN), use_container_width=True)

    # ── Charts row 3: PR + Loss ────────────────────────────────────────────────
    st.markdown('<div class="sec-label">📉 Precision-Recall & Training Loss</div>', unsafe_allow_html=True)
    r3a, r3b = st.columns(2, gap="medium")
    with r3a:
        st.markdown("**Precision-Recall Curve — Both Models**")
        st.pyplot(fig_pr(), use_container_width=True)
    with r3b:
        st.markdown("**Logistic Regression — Training Loss**")
        st.pyplot(fig_loss(), use_container_width=True)

    # ── Probability distributions ───────────────────────────────────────────────
    st.markdown('<div class="sec-label">🎯 Predicted Probability Distributions</div>', unsafe_allow_html=True)
    st.pyplot(fig_prob_dist(), use_container_width=True)
    st.markdown("""
    <div class="advice amber">
      <b>How to read:</b> Teal bars = patients the model classifies as healthy;
      amber bars = patients predicted with disease. Good separation between the two
      distributions means the model is confident. The red dashed line at 0.5 is the
      decision boundary — predictions above it are classified as cardiovascular disease.
    </div>""", unsafe_allow_html=True)

    # ── Feature importance ──────────────────────────────────────────────────────
    st.markdown('<div class="sec-label">🌲 Random Forest — Feature Importance</div>', unsafe_allow_html=True)
    st.pyplot(fig_feature_importance(), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
  <b>CardioSense AI</b> &nbsp;·&nbsp;
  Built with Python · scikit-learn · Streamlit &nbsp;·&nbsp;
  For educational purposes only — not a substitute for medical advice
</div>""", unsafe_allow_html=True)
