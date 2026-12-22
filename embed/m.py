import pickle,numpy as np,csv
d=pickle.load(open("/tmp/claude-1000/s/265075970855/scratchpad/esm.pkl","rb"));K=list(d);M=np.stack([d[k] for k in K]);Mn=M/np.linalg.norm(M,axis=1)[:,None]
R=list(csv.DictReader(open("/tmp/claude-1000/s/265075970855/scratchpad/edges.csv")));H=[r["human"] for r in R];B=[r["bacterial"] for r in R];print(len(R),len(set(H)),len(set(B)))
u=[l.strip() for l in open("/tmp/claude-1000/s/265075970855/scratchpad/uniq.txt") if l.strip()];print('uniq file',len(u),'in pkl',len(set(u)&set(K)),'pkl missing from uniq',len(set(K)-set(u)))
hs=set(H);bs=set(B);print('pkl keys in edge humans',len(hs&set(K)),'edge bact',len(bs&set(K)))
for f,ids in [('human',list(dict.fromkeys(H))),('bact',list(dict.fromkeys(B)))]:
    A=np.load(f'/tmp/claude-1000/s/265075970855/scratchpad/{f}_concat_emb.npy')[:,128:];An=A/np.linalg.norm(A,axis=1)[:,None]
    s=An@Mn.T;o=np.sort(s,1);j=s.argmax(1);m=o[:,-1];gap=o[:,-1]-o[:,-2]
    ok=m>0.999;print(f,'n',len(A),'edge-unique',len(ids),'strong rows',ok.sum(),'strong w/ gap>0.001',(ok&(gap>0.001)).sum(),'distinct strong',len(set(j[ok])))
    for nm,order in [('appearance',ids),('sorted',sorted(ids))]:
        print(' ',nm,'hits',sum(1 for i in np.where(ok)[0] if i<len(order) and order[i]==K[j[i]]))
