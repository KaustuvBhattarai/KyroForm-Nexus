import re,glob,collections
BACT={632,1392,177416,585054,29494,749535,749531,83334,930944,1223504,521000,471874,158484,272624,749550,1485952,472695,119856,1398493,623,1280,1563222,83333,1002368,522492,596329,169963,1314,257313,212717,562,301447,83332,574521,90371,882,272623,585396,500638,119602,1320}
GUT_TARGET=re.compile(r'bacteroid|phocaeicola|faecalibacter|roseburia|prevotella|bifidobacter|akkermansia|eubacter|parabacteroid|blautia',re.I)
INFER=re.compile(r'predict|infer|computation|text mining|curated by|sequence based|structure based',re.I)
def acc(s):
    for x in s.split('|'):
        if x.startswith('uniprotkb:'): return x[10:].split('-')[0] if False else x[10:]
    return None
rows=[];drop=collections.Counter();seen=set()
for fn in sorted(glob.glob('raw/intact_*.tsv')):
  for l in open(fn):
    f=l.rstrip('\n').split('\t')
    m=re.match(r'taxid:(-?\d+)',f[10].split('|')[-1])
    if not m: continue
    t=int(m.group(1))
    if t not in BACT: continue
    nm=re.search(r'\((.*)\)',f[10].split('|')[-1]).group(1).strip('"')
    meth=re.search(r'\((.*)\)',f[6]).group(1); typ=re.search(r'\((.*)\)',f[11]).group(1)
    if INFER.search(meth): drop[meth]+=1; continue
    h,mc=acc(f[0]),acc(f[1])
    if not h or not mc or not f[0].startswith('uniprotkb:') : drop['no uniprot']+=1; continue
    ids=re.findall(r'intact:(EBI-\d+)',f[13]); 
    k=(h,mc,meth,ids[0] if ids else f[8])
    if k in seen: continue
    seen.add(k); rows.append((h,mc,nm,meth,typ,'IntAct',ids[0] if ids else ''))
with open('data/experimental_ppis.tsv','w') as o:
    o.write('human_acc\tmicrobe_acc\tmicrobe_organism\tdetection_method\tevidence_type\tsource_db\tsource_id\n')
    for r in rows: o.write('\t'.join(r)+'\n')
print(len(rows),'rows; dropped',dict(drop))
print('distinct human',len({r[0] for r in rows}),'microbe',len({r[1] for r in rows}))
print('target-genus rows',sum(1 for r in rows if GUT_TARGET.search(r[2])))
c=collections.Counter(r[2] for r in rows)
for k,v in c.most_common(12): print(v,k)
print(collections.Counter(r[3] for r in rows).most_common(8))
