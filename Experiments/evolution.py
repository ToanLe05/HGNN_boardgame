"""Whole-agent elite evolution with explicit parent pools and audited operators.

This is a new experiment runner; it does not alter legacy modular ESP archives.
"""
import copy,math,random
import torch
from hgnn_boardgame.population import state_hash


def sigma(settings,generation,burst=False):
 value=settings['mutation_sigma']*settings['sigma_decay']**max(0,generation-1)
 if burst:value*=settings['burst_multiplier']
 return max(settings['sigma_min'],min(settings['sigma_max'],value))


def variation(left,right,settings,generator,*,generation=1,burst=False):
 a={k:v.detach().cpu() for k,v in left.state_dict().items()};b={k:v.detach().cpu() for k,v in right.state_dict().items()};out={};crossed={};mutated=0;total=0
 if any(not any(name.startswith(prefix) for name in a) for prefix in settings['freeze']):raise ValueError('Unknown evolution freeze prefix')
 use_cross=bool(torch.rand((),generator=generator)<settings['crossover_rate'])
 use_mut=bool(torch.rand((),generator=generator)<settings['mutation_child_probability']);sd=sigma(settings,generation,burst)
 for name,x in a.items():
  y=b[name]
  if any(name.startswith(prefix) for prefix in settings['freeze']):out[name]=x.clone();crossed[name]=x.clone();continue
  if not x.is_floating_point():out[name]=x.clone();continue
  if use_cross:
   if settings['crossover']=='uniform':z=torch.where(torch.rand(x.shape,generator=generator)<settings['parent_a_probability'],x,y)
   elif settings['crossover']=='arithmetic':z=settings['parent_a_probability']*x+(1-settings['parent_a_probability'])*y
   else:
    lo=torch.minimum(x,y);hi=torch.maximum(x,y);span=hi-lo
    z=lo-settings['blend_alpha']*span+torch.rand(x.shape,generator=generator)*(1+2*settings['blend_alpha'])*span
  else:z=x.clone()
  # Incidence is a binary buffer, controlled separately from parameter noise.
  if name.endswith('incidence'):
   z=(z>=.5).to(z.dtype);crossed[name]=z.clone()
   flip=torch.rand(z.shape,generator=generator)<settings['topology_bit_flip_rate'] if use_mut else torch.zeros_like(z,dtype=torch.bool)
   out[name]=torch.where(flip,1-z,z);mutated+=int(flip.sum());total+=z.numel();continue
  crossed[name]=z.clone();mask=torch.rand(z.shape,generator=generator)<settings['mutation_rate'] if use_mut else torch.zeros_like(z,dtype=torch.bool)
  if settings['mutation']=='gaussian':noise=torch.randn(z.shape,generator=generator)*sd;z=z+mask*noise
  elif settings['mutation']=='uniform':noise=(2*torch.rand(z.shape,generator=generator)-1)*sd;z=z+mask*noise
  else:z=torch.where(mask,torch.randn(z.shape,generator=generator)*sd,z)
  if settings['weight_clip'] is not None:z=z.clamp(-settings['weight_clip'],settings['weight_clip'])
  mutated+=int(mask.sum());total+=z.numel();out[name]=z
 if any(not torch.isfinite(v).all() for v in out.values() if v.is_floating_point()):raise ValueError('Genetic operators produced nonfinite weights')
 child=copy.deepcopy(left).cpu();child.load_state_dict(out);child.requires_grad_(True)
 return child,dict(crossover_applied=use_cross,mutation_applied=use_mut,sigma=sd,mutated_elements=mutated,eligible_elements=total,
   parent_a_hash=state_hash(a),parent_b_hash=state_hash(b),after_crossover_hash=state_hash(crossed),child_hash=state_hash(out))


def reproduce(elites,settings,*,generation,seed,burst=False):
 rng=random.Random(seed);gen=torch.Generator().manual_seed(seed)
 pool=elites[:max(1,math.ceil(len(elites)*settings['parent_fraction']))]
 keep=min(settings['population_size'],math.ceil(len(elites)*settings['keep_fraction']))
 population=[dict(id=e['id'],core=e['core'],parent_ids=[e['id']],retained=True) for e in elites[:keep]];audit=[]
 def parent():
  if settings['selection']=='uniform':return rng.choice(pool)
  if settings['selection']=='rank':return rng.choices(pool,weights=list(range(len(pool),0,-1)),k=1)[0]
  candidates=rng.choices(range(len(pool)),k=settings['tournament_size']);return pool[min(candidates)]
 while len(population)<settings['population_size']:
  a,b=parent(),parent();child,record=variation(a['core'],b['core'],settings,gen,generation=generation,burst=burst)
  hypermutant=rng.random()<settings['hypermutation_fraction']
  if hypermutant:
   # Immigrants are perturbed champion copies, not silently unrelated checkpoints.
   wild=dict(settings,mutation_child_probability=1.,mutation_rate=1.,mutation_sigma=settings['sigma_max'],sigma_decay=1.)
   child,extra=variation(child,child,wild,gen,generation=1,burst=True);record['extra_hypermutation']=extra;record['pre_hypermutation_hash']=record['child_hash'];record['child_hash']=extra['child_hash']
  identifier=f'g{generation:03d}_child{len(population):03d}'
  record.update(id=identifier,parent_a=a['id'],parent_b=b['id'],parent_pool_size=len(pool),hypermutant=hypermutant)
  population.append(dict(id=identifier,core=child,parent_ids=[a['id'],b['id']],retained=False));audit.append(record)
 return population,dict(generation=generation,parent_pool=[e['id'] for e in pool],retained=[e['id'] for e in elites[:keep]],children=audit,burst=burst,
   selection_basis='previous evaluated elite rank; any memetic SAC training precedes variation and is recorded separately')
