"""E-commerce recommender: synthetic logs -> candidates -> LightGBM ranker -> evaluation."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
rng = np.random.default_rng(42)

CATS = {"Electronics":["headphones","speaker","keyboard","webcam","charger"],
        "Fitness":["yoga mat","dumbbell","bottle","tracker","resistance band"],
        "Kitchen":["blender","kettle","pan","knife set","toaster"],
        "Books":["novel","cookbook","biography","textbook","comic"],
        "Fashion":["sneakers","backpack","jacket","watch","sunglasses"]}
BRANDS = ["Nova","Orbit","Kite","Ember","Pine"]

def make_data():
    items=[]
    for n in range(300):
        cat=list(CATS)[n%5]; kind=CATS[cat][(n//5)%5]; b=rng.choice(BRANDS)
        items.append((f"I{n:03}",f"{b} {kind} {n}",cat,b,int(rng.integers(200,5000))))
    items=pd.DataFrame(items,columns=["item_id","title","category","brand","price"])
    pop=rng.pareto(1.5,300)+.2
    ev=[]
    for u in range(800):
        fav=rng.choice(list(CATS),2,replace=False)
        p=pop*np.where(items.category.isin(fav),8,1); p/=p.sum()
        for ts in np.sort(rng.uniform(0,60,rng.integers(10,40))):
            ev.append((f"U{u:03}",items.item_id[rng.choice(300,p=p)],
                       rng.choice(["view","cart","purchase"],p=[.75,.15,.10]),ts))
    return items, pd.DataFrame(ev,columns=["user_id","item_id","event","ts"])

class Recommender:
    def __init__(self):
        self.items, ev = make_data()
        a,b = ev.ts.quantile([.70,.85])
        self.train, self.val, self.test = ev[ev.ts<=a], ev[(ev.ts>a)&(ev.ts<=b)], ev[ev.ts>b]
        self.ids=self.items.item_id.to_numpy()
        self.ix={i:n for n,i in enumerate(self.ids)}
        self.cat=self.items.category.to_numpy()

    def build(self, hist):
        """Feature store and similarity matrices from the history only."""
        w=hist.event.map({"view":1,"cart":3,"purchase":5})
        m=(hist.assign(s=w).pivot_table(index="user_id",columns="item_id",values="s",aggfunc="sum")
           .reindex(columns=self.ids).fillna(0))
        self.users={u:r for u,r in zip(m.index,m.to_numpy())}
        B=(m.to_numpy()>0).astype(float)
        norm=np.sqrt(B.sum(0))+1e-9
        self.co=B.T@B/np.outer(norm,norm); np.fill_diagonal(self.co,0)
        X=TfidfVectorizer().fit_transform(self.items.title.str.replace(r"\d+","",regex=True)+" "+self.items.category)
        self.text=(X@X.T).toarray()
        p=m.to_numpy().sum(0); self.pop=p/p.max()

    def features(self,user):
        h=self.users.get(user,np.zeros(len(self.ids))); t=h.sum()+1e-9
        cats={c:h[self.cat==c].sum()/t for c in CATS}
        price=self.items.price.to_numpy()
        avg=(h@price)/t if h.sum() else price.mean()
        return np.column_stack([self.co@h/t, self.text@h/t, self.pop,
               [cats[c] for c in self.cat], np.abs(price-avg)/5000, h>0, h])

    def candidates(self,F,n=100):
        out=set()
        for col in (0,1,2,3,6): out.update(np.argsort(-F[:,col])[:n//2])
        return np.array(sorted(out))

    def fit(self):
        self.build(self.train)
        truth=self.val[self.val.event!="view"].groupby("user_id").item_id.apply(set)
        X,y,g=[],[],[]
        for u,t in truth.items():
            F=self.features(u); c=self.candidates(F)
            lab=np.isin(self.ids[c],list(t)).astype(int)
            if lab.any(): X.append(F[c]); y.extend(lab); g.append(len(c))
        self.model=lgb.train(dict(objective="lambdarank",learning_rate=.03,num_leaves=15,
            min_data_in_leaf=100,verbosity=-1,seed=42,deterministic=True),
            lgb.Dataset(np.vstack(X),label=y,group=g),num_boost_round=150)
        self.build(pd.concat([self.train,self.val]))

    def recommend(self,user,k=10,explore=0.1,max_per_cat=5):
        F=self.features(user); c=self.candidates(F)
        if user in self.users:
            order=c[np.argsort(-self.model.predict(F[c]))]
        else:                      # cold start: popular items
            order=np.argsort(-self.pop)
        out,count=[],{}
        for i in order:
            if count.get(self.cat[i],0)<max_per_cat:
                out.append(i); count[self.cat[i]]=count.get(self.cat[i],0)+1
            if len(out)==k: break
        if rng.random()<explore:   # epsilon-greedy: swap last slot
            out[-1]=rng.choice(np.setdiff1d(np.arange(len(self.ids)),out))
        return self.items.iloc[out].to_dict("records")

def evaluate(r,k=10):
    truth=r.test[r.test.event!="view"].groupby("user_id").item_id.apply(set)
    popular=list(r.ids[np.argsort(-r.pop)][:k])
    res={}
    for name,fn in {"Popularity baseline":lambda u:popular,
                    "Hybrid + LightGBM":lambda u:[x["item_id"] for x in r.recommend(u,k,explore=0)]}.items():
        rec,nd=[],[]
        for u,t in truth.items():
            hits=[i in t for i in fn(u)]
            rec.append(sum(hits)/len(t))
            nd.append(sum(h/np.log2(n+2) for n,h in enumerate(hits))/sum(1/np.log2(n+2) for n in range(min(k,len(t)))))
        res[name]={"Recall@10":round(float(np.mean(rec)),3),"NDCG@10":round(float(np.mean(nd)),3)}
    return res,len(truth)

if __name__=="__main__":
    r=Recommender(); r.fit(); res,n=evaluate(r)
    events=len(r.train)+len(r.val)+len(r.test)
    print(json.dumps(res,indent=1),"test users:",n,"events:",events)
    demo={u:r.recommend(u,8,explore=0) for u in ["U001","U002","U003","NEW_USER"]}
    past={u:r.items.category[r.items.item_id.isin(r.train[r.train.user_id==u].item_id)].value_counts().index[:2].tolist() for u in demo}
    data=json.dumps(dict(res=res,demo=demo,past=past,n=n,events=events))
    open("demo.html","w").write(open("template.html").read().replace("__DATA__",data))
