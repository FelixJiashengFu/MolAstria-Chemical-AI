import os,faulthandler
faulthandler.enable()
faulthandler.dump_traceback_later(50,repeat=True)
os.environ.update(QT_QPA_PLATFORM='offscreen',HF_HUB_OFFLINE='1')
from scan import APP,BASE
from molsol import desktop
from molsol.ph_dialog import ScenarioDialog
from molsol.lab_dialog import LabDialog
from molsol.common import dump,load
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QEventLoop,QTimer
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt
from pathlib import Path
import csv,time,sys,tempfile
app=QApplication([])
w=desktop.Window()
w.resize(1160,838)
w.show()
QTest.qWait(175)
def done(limit=150,expected_error=False):
    start=time.monotonic()
    while w.job is not None:
        app.processEvents()
        time.sleep(.025)
        if time.monotonic()-start>limit:raise RuntimeError('Timeout')
    if not expected_error and w.error_msg:raise RuntimeError(w.error_msg)
    if expected_error:assert w.error_msg
    QTest.qWait(200)
def snap(name,widget=w):
    app.processEvents()
    widget.grab().save(str(BASE/'results'/f'{name}.png'))
def click(b):
    assert b.isEnabled() and b.isVisible()
    QTest.mouseClick(b,Qt.LeftButton);app.processEvents()
snap('window')
print('Saved initial window, loading on CPU',flush=True)
assert w.profile_data and w.example and w.selected=='auto'
w.device_box.setCurrentIndex(w.device_box.findData('cpu'))
w.input.setText('CC(=O)Oc1ccccc1C(=O)O')
w.target.setText('100')
click(w.run_button);done()
assert w.sample['device']=='cpu' and not w.example
click(w.tabs['intrinsic']);assert w.sample.get('intrinsic_support') is not None
assert '100' in w.target_label.text()
snap('window-s0')
ph=ScenarioDialog(w.profile_data['intrinsic'],w);ph.show();QTest.qWait(150)
assert not ph.export.isEnabled()
ph.kind.setCurrentIndex(1);ph.pka.setText('3.5');ph.span.setValue(.2);ph.ph.setValue(4.1)
assert ph.export.isEnabled() and len(ph.curve.points)==141
assert ph.curve.pick['pH']==4.1
snap('ph-curve',ph)
ph.pka.setText('nan');assert not ph.export.isEnabled()
ph.close()
lab=LabDialog(w.profile_data['intrinsic'],w);lab.show();QTest.qWait(100)
lab.mp.setText('135');lab.lp.setText('1.2');lab.estimate()
assert lab.export.isEnabled() and abs(lab.value['gse_logS']+1.8)<1e-6
snap('lab-estimate',lab)
lab.mp.setText('');assert not lab.export.isEnabled()
lab.close()
print('Profile switching, graph inference, target, pH and supplemental model passed',flush=True)
w.input.setText('CCO.O');click(w.run_button);done(expected_error=True)
assert w.profile_data is None and not w.save_button.isEnabled()
assert not w.ph_button.isEnabled()
click(w.tabs['buffer'])
with open(BASE/'cache/lab-queries.csv') as fp:queries=list(csv.DictReader(fp))
w.input.setText(queries[0]['SMILES']);click(w.run_button);done()
assert w.sample['endpoint']=='buffer'
w.start_calibration(BASE/'cache/lab-references.csv');done()
assert w.local_estimate.isVisible()
check=load(BASE/'cache/lab-check.json')
print('Simulated local',w.sample['local_logS'],check['calibrated'][0],flush=True)
assert abs(w.sample['local_logS']-check['calibrated'][0])<.001
snap('calibrated')
with tempfile.TemporaryDirectory() as td:
    target=Path(td)/'batch.csv'
    w.submit([('ok',queries[0]['SMILES']),('bad','CCO.O')],str(target));done()
    with target.open(encoding='utf-8-sig') as fp:batch=list(csv.DictReader(fp))
    assert len(batch)==10 and sum(bool(r['error']) for r in batch)==5
    assert sum(bool(r['local_logS']) for r in batch)==1
    assert next(r['local_interval_vs_target'] for r in batch if r['local_logS'])
w.calibrator=None
if w.mode.findData('compact')>=0:
    w.mode.setCurrentIndex(w.mode.findData('compact'))
    assert not w.strip.isVisible() and not w.lab_button.isVisible()
    w.input.setText(desktop.EXAMPLES['香豆素']);click(w.run_button);done()
    assert abs(w.sample['logS']+1.6199215)<.001
w.close()
print('GUI passed: profile, dialogs, invalidation, full calibration import, mixed batch, legacy model',flush=True)
faulthandler.cancel_dump_traceback_later()
