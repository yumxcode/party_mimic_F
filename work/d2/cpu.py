import sys, types, runpy
# CPU export only: mjlab simulation is not called; fail on any attempt.
def unavailable(*a, **kw):
    raise RuntimeError('mjlab not installed')
for mod, names in {'entity':'EntityCfg EntityArticulationInfoCfg','actuator':'BuiltinPositionActuatorCfg','envs.mdp':'dr','managers.event_manager':'RecomputeLevel','managers.scene_entity_config':'SceneEntityCfg'}.items():
    m = types.ModuleType('mjlab.'+mod)
    sys.modules[m.__name__]=m
    for n in names.split(): setattr(m,n,unavailable)
sys.modules['mjlab.asset_zoo.robots.unitree_g1.g1_constants']=types.SimpleNamespace(G1_ACTION_SCALE=None,G1_ARTICULATION=None,G1_XML=None,KNEES_BENT_KEYFRAME=None)
class Config(types.SimpleNamespace):
    InitialStateCfg=types.SimpleNamespace
sys.modules['mjlab.entity'].EntityCfg=Config
sys.modules['mjlab.entity'].EntityArticulationInfoCfg=Config
sys.modules['mjlab.actuator'].BuiltinPositionActuatorCfg=Config
sys.argv.pop(0)
runpy.run_path(sys.argv[0],run_name='__main__')
