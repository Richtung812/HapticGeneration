"""Uncalibrated, bandwidth-limited spatial deployment of real Slide signals.
This is a tiled engineering descriptor, not a learned spatial field or 10 kHz playback.
Channel 2 (indentation) is inactive for Slide and deliberately unused.
"""
import math
import numpy as np
POINTS=64
REFERENCE_SPEED=20.

def descriptor(signal):
    s=np.asarray(signal,dtype=float)
    if s.shape!=(5000,6) or not np.isfinite(s).all():raise ValueError('Slide waveform required')
    # 100 ms overlap-add makes a 400 ms tile; retain 40 Hz temporal band for Touch.
    frequency=np.fft.rfftfreq(5000,1/10000.)
    vibration_centered=s.copy();vibration_centered[:,3:6]-=s[:,3:6].mean(axis=0)
    low=np.fft.irfft(np.fft.rfft(vibration_centered,axis=0)*(frequency[:,None]<=40),n=5000,axis=0)
    w=np.linspace(0,1,1000)[:,None]
    tile=np.concatenate((low[1000:4000],low[4000:]*(1-w)+low[:1000]*w))
    tile[:,3:6]-=tile[:,3:6].mean(axis=0)
    # Pool vibration energy from all three generated acceleration axes.
    ac=s[:,3:6]-s[:,3:6].mean(axis=0)
    energy=np.sqrt(np.mean(ac*ac,axis=1))
    e=np.concatenate((energy[1000:4000],energy[4000:]*(1-w[:,0])+energy[:1000]*w[:,0]))
    bins=np.array_split(np.arange(4000),POINTS)
    values=[]
    for b in bins:
        normal=math.tanh(float(tile[b,0].mean())/.1)
        tangent=math.tanh(float(tile[b,1].mean())/.3)
        texture=math.tanh(float((tile[b,3:6] @ np.array([.25,.5,.25])).mean())/.04)
        envelope=min(4.,float(np.sqrt(np.mean(e[b]**2)))/.03819474163563993)
        values.append([normal,tangent,texture,envelope])
    values=np.asarray(values);spectrum=np.fft.rfft(values[:,3]);spectrum[3:]=0
    values[:,3]=np.clip(np.fft.irfft(spectrum,n=64),0,4)
    values=values.tolist()
    return dict(model_space_references={'normal':.1,'tangential':.3,'acceleration':.04,'vibration_rms':.03819474163563993},
        reference_note='Engineering scales in normalized model space; 20 mm/s is deployment reference, not a learned or calibrated spatial speed',
        piezo_length_mm=40.,piezo_max_envelope_hz=2.,schema='model_spatial_descriptor_v1',points=values,length_mm=.4*REFERENCE_SPEED,
        reference_speed_mm_s=REFERENCE_SPEED,touch_lowpass_hz=40.,overlap_seconds=.1,
        physical_mapping_calibrated=False,spatial_field_learned=False,
        channel_usage={'normal_force':'normal modulation','tangential_force':'drag modulation',
        'indentation':'unused: Slide inactive','acceleration_x_y_z':'low-band normal texture + pooled vibration envelope'},
        limitations='64-bin periodic 8-mm engineering tile; not six-channel fidelity or infinite generated material')

def validate(d):
    p=np.asarray(d['points'],dtype=float)
    if d.get('schema')!='model_spatial_descriptor_v1' or p.shape!=(64,4) or not np.isfinite(p).all():raise ValueError('Invalid waveform descriptor')
    if np.max(np.abs(p[:,:3]))>1 or np.min(p[:,3])<0 or np.max(p[:,3])>4 or not .5<=d['length_mm']<=20:raise ValueError('Descriptor domain')
    return p

def sample(d,x):
    p=validate(d);phase=(x/d['length_mm']*64)%64
    if phase>=64:phase=0.
    i=int(phase);a=phase-i
    return p[i]*(1-a)+p[(i+1)%64]*a

def target(plan,depth,velocity,x,limit=.2,ablation='full'):
    if not 0<limit<=.5:raise ValueError('Offline/live reviewed continuous cap must remain <= .5 N')
    c=plan['controller'];v=np.asarray(velocity,float);speed=math.hypot(v[0],v[2]);d=plan['waveform_descriptor']
    q=sample(d,x) if ablation=='full' else np.asarray([0,0,0,1.])
    normal_raw=max(0.,c['stiffness_N_per_mm']*depth-c['normal_damping_Ns_per_mm']*v[1]) if depth>0 else 0.
    normal=.55*limit*math.tanh(normal_raw/(.55*limit))
    if ablation=='full':normal*=.65+.35*(.5+.5*q[0])
    gate=math.tanh(speed/5.)*max(0.,min(1.,(80.-abs(v[0]))/40.))
    drag=0. if ablation=='base' else (c['friction_mu']*normal+c['viscous_Ns_per_mm']*speed)*math.tanh(speed/2.)
    if ablation=='full':drag*=.25+.75*abs(q[1])
    drag=min(.3*limit,drag)
    texture=0. if ablation!='full' else min(c['texture_amplitude_N'],.1*limit)*q[2]*gate*min(1.,depth) if depth>0 else 0.
    force=np.array([-drag*v[0]/speed if speed else 0.,max(0.,normal+texture),-drag*v[2]/speed if speed else 0.])
    if depth<=0:force[:]=0;normal=drag=texture=0.
    norm=float(np.linalg.norm(force));command=force*min(1.,limit/max(norm,1e-12))
    envelope=piezo_envelope(d,x,v[0])[0] if ablation=='full' else 1.
    piezo=0. if depth<=0 or speed<=1 else 32*math.tanh(.55*envelope*speed/(speed+10.)*min(1.,max(0.,depth)))
    if ablation=='base':piezo=0.
    return dict(normal_N=normal,friction_N=drag,texture_N=texture,model_target_N=force.tolist(),
        capped_command_N=command.tolist(),total_N=norm,limited=norm>limit,piezo_target_code=piezo,
        phase_mm=x%d['length_mm'],normal_contact_raw_N=normal_raw)

def piezo_envelope(d,x,vx):
    # Slow spatial envelope for 5 Hz host updates; above 2 Hz hold model mean energy.
    length=d['piezo_length_mm'];hz=2*abs(vx)/length;frozen=hz>d['piezo_max_envelope_hz']
    value=float(np.mean(validate(d)[:,3])) if frozen else float(sample(d,x*d['length_mm']/length)[3])
    return value,hz,frozen

def model_command(plan,nonce):
    import re
    if not re.fullmatch('[0-9a-f]{32}',nonce) or not re.fullmatch('[0-9a-f]{64}',plan['input_sha256']):raise ValueError('Invalid session/condition identity')
    p=validate(plan['waveform_descriptor']);c=plan['controller']
    fields=['MODEL_SLIDE',nonce,plan['input_sha256']]+[format(c[k],'.17g') for k in ('stiffness_N_per_mm','normal_damping_Ns_per_mm','friction_mu','viscous_Ns_per_mm','texture_amplitude_N','texture_period_mm')]
    fields += [format(plan['waveform_descriptor']['length_mm'],'.8g')]+[format(float(v),'.8g') for v in p.ravel()]
    command='|'.join(fields)
    if len(command.encode('ascii'))>=4096:raise ValueError('Descriptor exceeds bounded UDP packet')
    return command
