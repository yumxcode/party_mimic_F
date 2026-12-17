# Effectiveness checks for the sim2real fix-#2 training changes.
#
# partymimic/train.py exec()s the file named by PM_HOOK in its globals before the iterations listed in PM_HOOK_AT.
# 1) The new reward terms on the imagined window of the last policy step (CS: the starts S0 with their reference
#    frames f0, the imagined states Ss with frames Fs): their means next to the step reward, so the training log
#    records that the terms were active and how large they were relative to the tracking reward.
# 2) Whether the IMU tilt / gyro bias of xi actually changes the policy's observation (MDP.obs): the mean absolute
#    difference of the gravity, relative-orientation and angular-velocity blocks between the envs' xi and a zero xi.
with torch.no_grad():
    for _tag, _S, _f in (("start", CS["S0"], CS["f0"]), ("imag+1", CS["Ss"][0], CS["Fs"][0])):
        _p, _R, _v, _w, _q, _qd = _S
        _e_xy = ((motion.root_p[_f][:, :2] - _p[:, :2]) ** 2).sum(-1)
        _e_v = ((_v[:, :2] - motion.root_v[_f][:, :2]) ** 2).sum(-1)
        _bp, _, _bv, _ = kin.forward(_p, _R, _v, _w, _q, _qd)
        _c = torch.sigmoid((0.045 - _bp[..., mdp.feet, 2]) / 0.005)
        _slip = (_bv[..., mdp.feet, :2] ** 2).sum(-1)
        _slip_n = _slip / mdp.cfg.foot_slip_v0 ** 2 if mdp.cfg.foot_slip_v0 > 0 else _slip
        _r_xy = mdp.cfg.w_root_xy * torch.exp(-_e_xy / mdp.cfg.root_xy_std ** 2)
        _r_v = mdp.cfg.w_root_vxy * _e_v
        _r_slip = mdp.cfg.w_foot_slip * (_c * _slip_n).mean(-1)
        _w_td = getattr(mdp.cfg, "w_td_slip", 0.0)
        _r_td = torch.zeros_like(_r_slip)
        _td_share = torch.zeros(())
        _w_sc = getattr(mdp.cfg, "w_swing_clear", 0.0)
        _r_sc = torch.zeros_like(_r_slip)
        _swing = torch.zeros_like(_c)
        _low = torch.zeros_like(_c)
        if getattr(motion, "ref_contact", None) is not None:
            _rc = motion.ref_contact
            _f_next = torch.minimum(_f + 1, motion.clip_end[motion.clip_id[_f]])
            _c_ref = torch.maximum(_rc[_f], _rc[_f_next])
            _swing = 1 - _c_ref  # the reference foot is in swing now and in the next frame
            _low = torch.sigmoid((getattr(mdp.cfg, "swing_clear_z", 0.08) - _bp[..., mdp.feet, 2]) / 0.01)
            _pre_td = (1 - _c) * _c_ref
            _r_td = _w_td * (_pre_td * _slip / getattr(mdp.cfg, "td_slip_v0", 0.3) ** 2).mean(-1)
            _td_share = _pre_td.mean()
            _r_sc = _w_sc * (_swing * _low).mean(-1)
        _drag = _c * _swing  # the robot's foot is loaded while the reference foot swings (the dominant slip class of the replays)
        print(f"[fix2-hook] it {it} {_tag}: |xy err| mean {_e_xy.mean().sqrt():.3f} m, |dv_xy| rms {_e_v.mean().sqrt():.3f} m/s, "
              f"loaded-foot share {_c.mean():.2f}, loaded slip rms {((_c * _slip).sum() / _c.sum().clamp(min=1)).sqrt():.3f} m/s, "
              f"ref-swing share {_swing.mean():.2f}, loaded-while-ref-swings share {_drag.mean():.2f}, "
              f"drag slip rms {((_drag * _slip).sum() / _drag.sum().clamp(min=1e-6)).sqrt():.3f} m/s, "
              f"foot height in ref swing mean {(_bp[..., mdp.feet, 2] * _swing).sum() / _swing.sum().clamp(min=1e-6) * 100:.1f} cm, "
              f"pre-touchdown share {float(_td_share):.2f}, "
              f"r_xy mean {_r_xy.mean():.4f} (w {mdp.cfg.w_root_xy}, std {mdp.cfg.root_xy_std}), "
              f"r_vxy mean {_r_v.mean():.4f} (w {mdp.cfg.w_root_vxy}), "
              f"r_slip mean {_r_slip.mean():.4f} (w {mdp.cfg.w_foot_slip}, v0 {mdp.cfg.foot_slip_v0}), "
              f"r_td mean {_r_td.mean():.4f} (w {_w_td}, v0 {getattr(mdp.cfg, 'td_slip_v0', 0.3)}), "
              f"r_sc mean {_r_sc.mean():.4f} (w {_w_sc}, z {getattr(mdp.cfg, 'swing_clear_z', 0.08)}, low share in swing {((_low * _swing).sum() / _swing.sum().clamp(min=1e-6)):.2f}), "
              f"step reward mean {CS['rews'][0].mean() / 0.02:.3f} (/dt, all terms)", flush=True)
    _S = env.state()
    _o1 = mdp.obs(_S, env.a_prev, env.xi, env.f)
    _o0 = mdp.obs(_S, env.a_prev, torch.zeros_like(env.xi), env.f)
    _d = (_o1 - _o0).abs()
    _J = _S[4].shape[-1]
    print(f"[fix2-hook] it {it} obs tilt effect (mean abs): gravity {_d[:, 2 * _J + 3: 2 * _J + 6].mean():.5f}, "
          f"ang vel {_d[:, 2 * _J: 2 * _J + 3].mean():.5f}, ref-ori 6D {_d[:, 3 * _J + 6:].mean():.5f}; "
          f"xi imu_tilt mean abs {env.xi[:, layout.slices['imu_tilt']].abs().mean():.4f} rad, "
          f"gyro_bias {env.xi[:, layout.slices['gyro_bias']].abs().mean():.4f} rad/s", flush=True)
