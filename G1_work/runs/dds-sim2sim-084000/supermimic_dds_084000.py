import sys, os, json, time, signal, pty, select, subprocess, threading
from pathlib import Path
import numpy as np
import mujoco
from deploy.real_g1.policy_engine import G1_29DOF_SDK_JOINTS, load_motion_clip
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, LowCmd_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
from unitree_sdk2py.utils.crc import CRC

root=Path.cwd()
out=Path(sys.argv[2]).resolve()
bundle=root/'G1_work/artifacts/p7-backpack-iter-002048-aligned'
clip_path=out/'walk_forward_start_001__A021.npz'
onnx=root/'checkpoint_test/motion-10frames-round-084000/policy_motion.onnx'
domain=91
if sys.argv[1]=='sim':
    cfg=json.loads((bundle/'deploy_config.json').read_text())
    model=mujoco.MjModel.from_xml_path(str(bundle/'scene/scene.xml'))
    for k,v in cfg['physics_options'].items():
        if k=='gravity': model.opt.gravity[:]=v
        else: setattr(model.opt,k,v)
    for k,v in cfg['startup_model_fields'].items():
        getattr(model,k)[:]=v
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
    data=mujoco.MjData(model)
    mujoco.mj_setConst(model,data)
    clip=load_motion_clip(clip_path)
    with np.load(clip_path,allow_pickle=False) as npz:
        print('clip arrays',[(k,npz[k].shape) for k in npz.files],flush=True)
        ref_q=npz['joint_pos']
        ref_names=npz['joint_names'].tolist()
        root_key=next(k for k in ['root_pos_w','root_pos','body_pos_w'] if k in npz.files)
        quat_key=next(k for k in ['root_quat_w','root_quat','body_quat_w'] if k in npz.files)
        pos=npz[root_key]
        quat=npz[quat_key]
        init_xyz=pos[0] if pos.ndim==2 else pos[0,0]
        init_quat=quat[0] if quat.ndim==2 else quat[0,0]
    joints=[model.joint('robot/'+n) for n in G1_29DOF_SDK_JOINTS]
    qadr=np.array([j.qposadr.item() for j in joints])
    vadr=np.array([j.dofadr.item() for j in joints])
    ctl=np.array([np.flatnonzero(model.actuator_trnid[:,0]==j.id).item() for j in joints])
    ref_q=ref_q[:,[ref_names.index(n) for n in G1_29DOF_SDK_JOINTS]]
    data.qpos[:3]=init_xyz
    data.qpos[3:7]=init_quat
    data.qpos[qadr]=ref_q[0]
    mujoco.mj_forward(model,data)
    ChannelFactoryInitialize(domain,'lo')
    pub=ChannelPublisher('rt/lowstate',LowState_)
    pub.Init()
    sub=ChannelSubscriber('rt/lowcmd',LowCmd_)
    last=None
    counts=[0,0,0]
    crc=CRC()
    def oncmd(msg):
        global last
        counts[0]+=1
        if msg.crc!=crc.Crc(msg):
            counts[1]+=1
            return
        last=np.array([(m.mode,m.q,m.dq,m.kp,m.kd,m.tau) for m in msg.motor_cmd[:29]])
        if np.max(last[:,3])>0: counts[2]+=1
    sub.Init(oncmd,10)
    stop=False
    def end(*_):
        global stop
        stop=True
    signal.signal(signal.SIGTERM,end)
    deadline=time.monotonic()
    release=False
    rows=[]
    state=unitree_hg_msg_dds__LowState_()
    state.mode_machine=5
    print('DDS simulator ready, payload kg',model.body(cfg['control']['payload']['body']).mass.item(),flush=True)
    while not stop:
        if not release and (out/'release').exists():
            release=True
        if release:
            data.ctrl[:]=0
            if last is not None:
                # Recreate LowCmd torque using the position-actuator model plus
                # a correction for any difference between commanded and model gains.
                mode,q,dq,kp,kd,tau=last.T
                data.ctrl[ctl]=q
                actual=data.qpos[qadr]
                vel=data.qvel[vadr]
                expected=mode*(kp*(q-actual)+kd*(dq-vel)+tau)
                gain=model.actuator_gainprm[ctl,0]
                bias=model.actuator_biasprm[ctl,:3]
                native=gain*q+bias[:,0]+bias[:,1]*actual+bias[:,2]*vel
                correction=np.clip(expected,model.actuator_forcerange[ctl,0],model.actuator_forcerange[ctl,1])
                data.qfrc_applied[:]=0
                data.qfrc_applied[vadr]=correction
            mujoco.mj_step(model,data)
            rows.append((data.time,*data.qpos[:3],*data.qpos[qadr]))
        for i,m in enumerate(state.motor_state[:29]):
            m.q=float(data.qpos[qadr[i]])
            m.dq=float(data.qvel[vadr[i]])
        state.imu_state.quaternion=data.qpos[3:7].tolist()
        state.imu_state.gyroscope=data.qvel[3:6].tolist()
        pub.Write(state)
        deadline+=.005
        time.sleep(max(0,deadline-time.monotonic()))
        if deadline<time.monotonic()-.05: deadline=time.monotonic()
    np.savez_compressed(out/'sim_trace.npz', trace=np.asarray(rows), reference_q_sdk=ref_q)
    (out/'dds_counts.json').write_text(json.dumps(dict(received=counts[0],crc_bad=counts[1],position=counts[2])))
    sys.exit()

release=out/'release'
release.unlink(missing_ok=True)
with (out/'sim.log').open('wb') as slog, (out/'runner.log').open('wb') as log:
    sim=subprocess.Popen([sys.executable,'-u',__file__,'sim',str(out)], stdout=slog, stderr=subprocess.STDOUT)
    master,slave=pty.openpty()
    cmd=[sys.executable,'-u','Ge-deploy/deploy_real_g1.py',str(bundle),'--onnx',str(onnx),'--clip',str(clip_path),'--sim','--iface','lo','--domain-id',str(domain),'--end-mode','stop','--log-dir',str(out)]
    control=subprocess.Popen(cmd,stdin=slave,stdout=slave,stderr=slave)
    os.close(slave)
    buf=b''
    marks=set()
    end=time.monotonic()+55
    quit_after=None
    try:
        while time.monotonic()<end and control.poll() is None:
            if sim.poll() is not None: raise RuntimeError('sim exited, see sim.log')
            if quit_after and time.monotonic()>quit_after:
                os.write(master,b'q')
                quit_after=None
            if not select.select([master],[],[],.1)[0]: continue
            try: data=os.read(master,8192)
            except OSError: break
            log.write(data);log.flush()
            sys.stdout.buffer.write(data);sys.stdout.buffer.flush()
            buf+=data
            for key,pattern,char in [('init',b'State is currently PASSIVE',b's'),('run',b'[FSM] -> HOLD_INIT',b'r')]:
                if key not in marks and pattern in buf:
                    marks.add(key)
                    os.write(master,char)
            if 'release' not in marks and b'[FSM] -> POLICY_RUN' in buf:
                marks.add('release')
                release.touch()
            if 'end' not in marks and (b'[FSM] Clip finished' in buf or b'[SAFETY]' in buf or b'[FSM] WATCHDOG' in buf):
                marks.add('end')
                quit_after=time.monotonic()+.10
    finally:
        if control.poll() is None:
            control.terminate()
        control.wait(timeout=5)
        sim.terminate()
        sim.wait(timeout=5)
        os.close(master)
    if control.returncode or sim.returncode or 'end' not in marks:
        raise RuntimeError((control.returncode,sim.returncode,marks))

