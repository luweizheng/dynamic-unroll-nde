"""GPU regression checks for the formal NODE entry point; no timing claims."""
import argparse, hashlib, importlib.util, json
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp, equinox as eqx, diffrax, optax
import neural_ode as node

parser = argparse.ArgumentParser()
parser.add_argument('--output-dir', required=True)
parser.add_argument('--euler-reference', required=True)
parser.add_argument('--ralston-reference', required=True)
args = parser.parse_args()
ROOT = Path(args.output_dir)
ROOT.mkdir(parents=True, exist_ok=True)
assert jax.default_backend() == 'gpu'
jax.config.update('jax_enable_x64', False)
sync = node.synchronize

def dump(name, value):
    (ROOT/name).write_text(json.dumps(value, indent=2))

def digest(tree):
    h=hashlib.sha256()
    for x in jax.tree_util.tree_leaves(eqx.filter(tree,eqx.is_array)):
        h.update(np.asarray(x).tobytes())
    return h.hexdigest()

def setup(branch='B', k=1):
    dk,mk,lk=jax.random.split(jax.random.PRNGKey(5678),3)
    ts,ys=node.get_data(256,200,key=dk)
    m=node.NeuralODE(2,64,2,key=mk,diffrax_solver=branch=='A',unroll=k,solver=SOLVER)
    opt=optax.adabelief(0.003)
    state=opt.init(eqx.filter(m,eqx.is_inexact_array))
    batches=[x[0] for _,x in zip(range(3),node.dataloader((ys,),32,key=lk))]
    sync((ts,ys,m,state,batches))
    return ts,ys,m,opt,state,batches

def correctness():
    k=2
    records={}; arrays={}; refs={}
    for branch,uk in [('A',1),('B',1),('C',k)]:
        ts,ys,m,opt,state,batches=setup(branch,uk); batch=batches[0]
        trajectory=eqx.filter_jit(jax.vmap(m,in_axes=(None,0)))(ts,batch[:,0]); sync(trajectory)
        loss,grad=eqx.filter_jit(node.grad_loss)(m,ts,batch); sync((loss,grad))
        update= node.make_step(ts,batch,m,opt,state); sync(update)
        flat=lambda t: np.concatenate([np.asarray(x).reshape(-1) for x in jax.tree_util.tree_leaves(eqx.filter(t,eqx.is_array))])
        arr=np.asarray(trajectory); g=flat(grad); w=flat(update[1]); arrays[branch]=arr
        assert arr.shape==(32,200,2); np.testing.assert_array_equal(arr[:,0],np.asarray(batch[:,0]))
        assert np.isfinite(arr).all() and np.isfinite(g).all() and np.isfinite(float(loss))
        refs[branch]=(arr,g,w,float(loss))
        records[branch]=dict(k=uk,shape=list(arr.shape),first_time=float(ts[0]),last_time=float(ts[-1]),updates=199,loss=float(loss),gradient_finite=True,initial_model_sha256=digest(m),data_sha256=digest(ys),batches_sha256=digest(batches))
        if branch=='A':
            sol=diffrax.diffeqsolve(diffrax.ODETerm(m.func),(diffrax.Euler() if SOLVER=="euler" else diffrax.Bosh3()),t0=ts[0],t1=ts[-1],dt0=None,y0=batch[0,0],stepsize_controller=diffrax.StepTo(ts=ts),saveat=diffrax.SaveAt(ts=ts),adjoint=diffrax.RecursiveCheckpointAdjoint(),max_steps=199)
            sync(sol); records['A']['solver_stats']={str(a):(None if b is None else int(b)) for a,b in sol.stats.items()}; assert int(sol.stats['num_steps'])==199
    comparisons={}
    for a,b in [('A','B'),('B','C')]:
        x,g,w,l=refs[a]; y,h,v,n=refs[b]
        comparisons[a+'_'+b]=dict(trajectory_max_abs=float(np.max(np.abs(x-y))),endpoint_max_abs=float(np.max(np.abs(x[:,-1]-y[:,-1]))),gradient_max_abs=float(np.max(np.abs(g-h))),gradient_relative_l2=float(np.linalg.norm(g-h)/max(np.linalg.norm(g),1e-30)),updated_parameter_max_abs=float(np.max(np.abs(w-v))),loss_abs=abs(l-n))
        for u,vv in [(x,y),(g,h),(w,v), (np.array(l),np.array(n))]: np.testing.assert_allclose(u,vv,atol=1e-5,rtol=1e-4)
    np.savez(ROOT/(SOLVER+'-trajectories.npz'),times=np.asarray(ts),**arrays)
    dump(SOLVER+'-correctness.json',dict(passed=True,atol=1e-5,rtol=1e-4,configurations=records,comparisons=comparisons)); print('CORRECTNESS PASS',comparisons,flush=True)


def compare_reference(path):
    spec=importlib.util.spec_from_file_location('reference',path)
    ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    records={}
    for branch,k in [('A',1),('B',1),('C',2)]:
        ts,ys,m,opt,state,batches=setup(branch,k)
        _,mk,_=jax.random.split(jax.random.PRNGKey(5678),3)
        old=ref.NeuralODE(2,64,2,key=mk,diffrax_solver=branch=='A',unroll=k)
        old_state=opt.init(eqx.filter(old,eqx.is_inexact_array))
        max_loss=0.; max_param=0.
        for batch in batches:
            loss,m,state=node.make_step(ts,batch,m,opt,state)
            old_loss,old,old_state=ref.make_step(ts,batch,old,opt,old_state)
            sync((loss,m,state,old_loss,old,old_state))
            np.testing.assert_allclose(loss,old_loss,atol=1e-5,rtol=1e-4)
            max_loss=max(max_loss,abs(float(loss)-float(old_loss)))
            for x,y in zip(jax.tree_util.tree_leaves(eqx.filter(m,eqx.is_array)),jax.tree_util.tree_leaves(eqx.filter(old,eqx.is_array))):
                np.testing.assert_allclose(x,y,atol=1e-5,rtol=1e-4)
                max_param=max(max_param,float(np.max(np.abs(np.asarray(x)-np.asarray(y)))))
            for x,y in zip(jax.tree_util.tree_leaves(state),jax.tree_util.tree_leaves(old_state)):
                np.testing.assert_allclose(x,y,atol=1e-5,rtol=1e-4)
        records[branch]=dict(steps=3,max_loss_abs=max_loss,max_parameter_abs=max_param)
    dump(SOLVER+'-reference.json',records)
    print(SOLVER,'REFERENCE PASS',records,flush=True)

class TimeDependent(eqx.Module):
    def __call__(self,t,y,args=None):
        return t+y

def check_time_grid():
    # Nonuniform grid and time-dependent field catch t vs t+dt errors hidden by the MLP.
    ts=jnp.array([0., .01, .05, .14, .3],dtype=jnp.float32)
    y0=jnp.array([.2,-.1],dtype=jnp.float32)
    expected=[np.asarray(y0)]; y=np.asarray(y0)
    for t,h in zip(np.asarray(ts[:-1]),np.diff(np.asarray(ts))):
        if SOLVER=='euler':y=y+h*(t+y)
        else:
            k1=t+y;k2=t+h/2+y+h*k1/2;k3=t+3*h/4+y+3*h*k2/4
            y=y+h*(2*k1/9+k2/3+4*k3/9)
        expected.append(y)
    for impl,k in [(False,1),(False,2),(True,1)]:
        m=node.NeuralODE(2,64,2,key=jax.random.PRNGKey(0),solver=SOLVER,unroll=k,diffrax_solver=impl)
        m=eqx.tree_at(lambda x:x.func,m,TimeDependent())
        actual=m(ts,y0);sync(actual)
        np.testing.assert_allclose(actual,np.asarray(expected),atol=1e-6,rtol=1e-5)
    dump(SOLVER+'-nonuniform.json',dict(passed=True,times=np.asarray(ts).tolist(),updates=4,atol=1e-6,rtol=1e-5))
    print(SOLVER,'NONUNIFORM PASS',flush=True)

for SOLVER in ['euler','ralston']:
    correctness()
    check_time_grid()
    compare_reference(getattr(args,SOLVER+'_reference'))
(ROOT/'PASS').write_text('Euler and Ralston: full-size correctness, nonuniform time-dependent field, three-step archived-reference regression passed.\n')
