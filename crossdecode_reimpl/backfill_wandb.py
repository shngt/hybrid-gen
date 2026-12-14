import os, json, glob, wandb
B="/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output"
def tags_for(n):
    t=[]
    if 'sdf' in n and 'sob' not in n: t.append('sdf-only')
    if 'sobolev' in n: t.append('sobolev')
    if n.startswith('pc_'): t.append('pc-only')
    if 'joint' in n: t.append('joint')
    if 'nvf' in n or 'near' in n: t.append('near-only')
    if 'farcap' in n: t.append('farcap')
    if 'farw' in n: t.append('far-weight')
    if '64' in n: t.append('latent64')
    else: t.append('latent32')
    return t
for lp in sorted(glob.glob(f"{B}/*/log.txt")):
    name=os.path.basename(os.path.dirname(lp))
    rows=[json.loads(l) for l in open(lp) if l.strip()]
    if not rows: print("skip empty", name); continue
    r=wandb.init(project="hybrid-gen", name=name, reinit=True, resume=False,
                 tags=tags_for(name), config={"run_dir":name,"max_epoch":rows[-1].get('epoch')})
    n=0
    for x in rows:
        step=x.get('epoch')
        if step is None: continue
        m={k:v for k,v in x.items() if isinstance(v,(int,float)) and k!='epoch'}
        if m: wandb.log(m, step=int(step)); n+=1
    r.finish()
    print(f"backfilled {name}: {n} epochs", flush=True)
print("ALL DONE")
