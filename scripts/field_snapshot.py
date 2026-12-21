"""Read-only comparison against the pre-import SQLite snapshot."""
import sqlite3
from pathlib import Path
import pandas as pd

root=Path(__file__).resolve().parents[1]
out=root/'outputs/v2/stage6'
export=root/'docs/v2/tracking'
export.mkdir(exist_ok=True,parents=True)
db=sqlite3.connect((root/'mlflow.db').as_uri()+'?mode=ro',uri=True)
db.execute('attach database ? as old',((out/'pre_import.db').as_uri()+'?mode=ro',))
for name in ('experiments','runs','metrics','latest_metrics','params','tags','model_versions',
             'model_version_tags','registered_model_aliases','logged_models','logged_model_params','logged_model_tags'):
    assert not db.execute(f'select * from old.{name} except select * from main.{name}').fetchone(),name
    if name in ('runs','metrics','latest_metrics','params','tags'):
        assert not db.execute(f'select * from main.{name} where run_uuid in (select run_uuid from old.runs) except select * from old.{name}').fetchone(),name
    print(name,db.execute(f'select count(*) from old.{name}').fetchone()[0],'preserved')
runs=pd.read_sql("""select e.name experiment,r.experiment_id,r.name,r.run_uuid run_id,r.start_time,r.end_time,r.status,t.value origin
from runs r join experiments e using(experiment_id) left join tags t on t.run_uuid=r.run_uuid and t.key='origin'
order by r.start_time""",db)
all_runs=runs.copy()
runs=runs[runs.experiment.str.startswith('PotatoVision-V2-')].copy()
cam='00d52490c0ba4c618c76314526b12f78'
assert runs.loc[runs.experiment=='PotatoVision-V2-CAM-Comparison','run_id'].tolist()==[cam]
assert len(runs)==runs.run_id.nunique()==27 and runs.status.eq('FINISHED').all()
assert runs.experiment.nunique()==9 and runs.loc[runs.run_id!=cam,'origin'].eq('retrospective').all()
old={r[0] for r in db.execute('select run_uuid from old.runs')}
assert len(old)==54 and len(all_runs)==81 and set(all_runs.run_id)==old | set(runs.run_id)
imports=pd.read_csv(out/'mlflow_runs.csv')
assert set(pd.read_csv(out/'first_import.csv').run_id)==set(imports.run_id) and len(imports)==24
assert set(runs.run_id)==set(imports.run_id)|set(pd.read_csv(out/'registry.csv').registry_run)|{cam}
print(runs.groupby('experiment').size())
all_runs.to_csv(export/'all_runs.csv',index=False)
runs.to_csv(export/'tracking.csv',index=False)
for name in ['metrics','params']:
    data=pd.read_sql(f'select * from {name} where run_uuid in (select run_uuid from runs join experiments e using(experiment_id) where e.name like "PotatoVision-V2-%")',db)
    data.to_csv(export/f'tracking_{name}.csv',index=False)
    print(name,len(data))
print(db.execute('select * from registered_model_aliases').fetchall())
