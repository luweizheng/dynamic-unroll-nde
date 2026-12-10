"""V100 regression: equations, archived paths, gradients, and carried Adam state."""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp, jax.random as jr
import equinox as eqx
import optax


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def compare(a, b):
    aa = jax.tree_util.tree_leaves(eqx.filter(a, eqx.is_array))
    bb = jax.tree_util.tree_leaves(eqx.filter(b, eqx.is_array))
    assert len(aa) == len(bb)
    maximum, passed = 0.0, True
    for x, y in zip(aa, bb):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape
        if x.size:
            maximum = max(maximum, float(np.max(np.abs(x.astype(float) - y.astype(float)))))
        passed &= bool(np.isfinite(x).all() and np.isfinite(y).all() and np.allclose(x, y, atol=1e-5, rtol=1e-4))
    return dict(passed=passed, max_abs=maximum, atol=1e-5, rtol=1e-4)


def reference(m, y, t0, dt, n, key, dual):
    # Explicit Euler-Maruyama recurrence, no scan and no candidate step helper.
    _, key = jr.split(key)
    states = []
    for i in range(n):
        t = jnp.full((1,), t0 + i * dt)
        noise_key, key = jr.split(key)
        dw = jr.normal(noise_key, (m.noise_size,)) * jnp.sqrt(dt)
        sigma = m.step.sf(t, y) if dual else m.step.sf
        y = y + m.step.mf(t, y) * dt + jnp.dot(sigma, dw)
        states.append(y)
    return jnp.stack(states)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--original-dir', required=True)
    p.add_argument('--output-dir', required=True)
    args = p.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    assert jax.default_backend() == 'gpu' and len(jax.devices()) == 1
    results = dict(devices=[str(d) for d in jax.devices()], cases=[])
    for dual in (False, True):
        filename = 'synthetic_mu_sigma_eqx.py' if dual else 'synthetic_mu_eqx.py'
        mod = load('candidate_' + str(dual), Path(__file__).with_name(filename))
        old = load('archive_' + str(dual), Path(args.original_dir) / filename)
        for dim, width, n in [(4, 8, 7), (16, 64, 20)]:
            kwargs = dict(noise_size=dim, hidden_size=dim, key=jr.PRNGKey(42))
            kwargs.update(dict(mu_width_size=width, sigma_width_size=width, mu_depth=2, sigma_depth=2)
                          if dual else dict(width_size=width, depth=2))
            m = mod.NeuralSDE(**kwargs); archived = old.NeuralSDE(**kwargs)
            y0 = jnp.ones((3, dim)); key = jr.PRNGKey(13)
            ref = lambda m, y, key: reference(m, y, 0.2, 0.1, n, key, dual)
            ref_loss = lambda m, key: jnp.sum(jnp.mean(jax.vmap(lambda y: ref(m, y, key))(y0), axis=0))
            ref_grad = eqx.filter_jit(eqx.filter_value_and_grad(ref_loss))
            features = m.make_cost_model_feature()
            assert len(features) == 13 and np.isfinite(features).all()
            assert features[8] == (4 if dual else 2) and sum(features[9:13]) == features[8]
            actual_params = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(m.step, eqx.is_array)))
            assert features[6] == actual_params / 1e6
            reference_traj = eqx.filter_jit(ref)(m, y0[0], key)
            archived_traj = eqx.filter_jit(lambda m: m(y0[0], .2, .1, n, 1, key))(archived)
            baseline = compare(reference_traj, archived_traj)
            for k in (1, 2, 5):
                case = dict(script=filename, dim=dim, width=width, updates=n, k=k, features=features,
                            archived_trajectory=baseline)
                trajectory = eqx.filter_jit(lambda m: m(y0[0], .2, .1, n, k, key))(m)
                case['all_intermediate_states'] = compare(reference_traj, trajectory)
                case['final_state'] = compare(reference_traj[-1], trajectory[-1])
                v, g = eqx.filter_jit(mod.grad_loss)(m, y0, .2, .1, n, k, key)
                rv, rg = ref_grad(m, key)
                case['initial_loss'] = compare(rv, v); case['initial_gradient'] = compare(rg, g)
                opt = optax.adam(optax.exponential_decay(.01, 1, .999))
                model = m; model_ref = m
                state = opt.init(eqx.filter(m, eqx.is_inexact_array)); state_ref = state
                @eqx.filter_jit
                def ref_step(model, state, key):
                    value, grads = eqx.filter_value_and_grad(ref_loss)(model, key)
                    updates, state = opt.update(grads, state)
                    return value, eqx.apply_updates(model, updates), state
                case['training_updates'] = []
                train_key = key
                for i in range(5):
                    train_key, _ = jr.split(train_key)
                    v, model, state = mod.train_step(model, y0, .2, .1, n, opt, state, k, train_key)
                    rv, model_ref, state_ref = ref_step(model_ref, state_ref, train_key)
                    case['training_updates'].append(dict(step=i+1, loss=compare(rv,v),
                        parameters=compare(model_ref,model), optimizer=compare(state_ref,state)))
                case['model_changed'] = not compare(m, model)['passed']
                case['final_trajectory'] = compare(eqx.filter_jit(ref)(model_ref,y0[0],key),
                    eqx.filter_jit(lambda m: m(y0[0],.2,.1,n,k,key))(model))
                tag=f'{"dual" if dual else "single"}-{dim}-k{k}'
                np.savez(out/(tag+'.npz'), reference_trajectory=np.asarray(reference_traj), trajectory=np.asarray(trajectory))
                results['cases'].append(case)
                (out/'verification.json').write_text(json.dumps(results,indent=2))
                print(tag, json.dumps(case), flush=True)
    def passed(x):
        if isinstance(x,dict):
            return x.get('passed',True) and all(passed(v) for v in x.values())
        if isinstance(x,list): return all(passed(v) for v in x)
        return True
    results['all_checks_passed']=bool(passed(results) and all(c['model_changed'] for c in results['cases']))
    (out/'verification.json').write_text(json.dumps(results,indent=2))
    assert results['all_checks_passed'], 'See individual failures in verification.json'

if __name__ == '__main__':
    main()
