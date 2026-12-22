import zipfile,pickle,numpy as np,sys,collections
S=sys.argv[1]
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if n=='_rebuild_tensor_v2': return lambda st,off,size,stride,*a: ('T',st,off,size,stride)
        if n=='FloatStorage': return 'f4'
        if m=='collections' and n=='OrderedDict': return collections.OrderedDict
        return super().find_class(m,n)
    def persistent_load(s,pid): return pid
for f in ['human_concat_emb','bact_concat_emb']:
    z=zipfile.ZipFile(f'{S}/{f}.pt'); d=U(z.open(f'{f}/data.pkl')).load()
    print(f,type(d),d if not isinstance(d,tuple) else d[2:5], d[1] if isinstance(d,tuple) else '')
    _,st,off,size,stride=d
    a=np.frombuffer(z.read(f'{f}/data/0'),dtype='<f4').reshape(size)
    np.save(f'{S}/{f}.npy',a)
    n=np.linalg.norm(a,axis=1)
    print(a.shape,a.dtype,'nan',np.isnan(a).sum(),'inf',np.isinf(a).sum(),'norm min/med/max',n.min(),np.median(n),n.max())
    print('rows unique',len(np.unique(a,axis=0)),'col std mean',a.std(0).mean(),'zero rows',(n==0).sum())
    u=a/np.maximum(n[:,None],1e-9); idx=np.random.default_rng(0).choice(len(a),(2000,2)); c=(u[idx[:,0]]*u[idx[:,1]]).sum(1)[idx[:,0]!=idx[:,1]]
    print('random pair cosine mean/min/max',c.mean(),c.min(),c.max())
    print('first-half vs second-half norm', np.linalg.norm(a[:,:a.shape[1]//2],axis=1).mean(), np.linalg.norm(a[:,a.shape[1]//2:],axis=1).mean())
