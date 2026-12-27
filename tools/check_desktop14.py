"""Offline integration checks for the source or portable build. No interaction with the live desktop."""
import csv
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.update(QT_QPA_PLATFORM="offscreen", HF_HUB_OFFLINE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QTimer
from molsol import desktop
from molsol.experiment_dialog import TemperatureDialog, ScreenDialog
from molsol.lab_dialog import LabDialog
from molsol.ph_dialog import ScenarioDialog
from molsol.cli import write_csv

app = QApplication([])
dest = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if dest:
    dest.mkdir(parents=True, exist_ok=True)
w = desktop.Window()
w.resize(1154, 840)
w.show()


def events(delay=.12):
    start = time.monotonic()
    while time.monotonic()-start < delay:
        app.processEvents()
        time.sleep(.015)


def done(bad=False):
    limit = time.monotonic()+145.
    while w.job is not None:
        app.processEvents()
        time.sleep(.025)
        if time.monotonic() > limit:
            raise RuntimeError('Prediction timed out')
    events()
    if bad:
        assert w.error_msg
    elif w.error_msg:
        raise RuntimeError(w.error_msg)


def snap(name, widget):
    events()
    if dest:
        assert widget.grab().save(str(dest/(name+'.png')))


def test():
    events()
    assert w.profile_data and len(w.profile_data)==6 and w.example
    assert w.screen_data['p_ge_30_mg_L'] is None
    assert w.screen_button.isEnabled() and w.temp_button.isEnabled()
    snap('home', w)
    w.resize(900, 645)
    snap('compact-window', w)
    w.resize(1154, 840)
    screen = ScreenDialog(w.screen_data, w)
    screen.show()
    snap('screen', screen)
    assert screen.download.isEnabled()
    screen.close()
    curve = TemperatureDialog(w.profile_data['water'], w)
    curve.show()
    snap('estimated', curve)
    assert 'estimated_water' == curve.row['reference_kind']
    curve.source.setCurrentIndex(1)
    assert not curve.download.isEnabled()
    curve.editors[0][2].setText('-2.00')
    assert curve.download.isEnabled() and curve.row['reference_kind']=='measured'
    curve.source.setCurrentIndex(2)
    curve.editors[1][1].setValue(32.)
    curve.editors[1][2].setText('-1.58')
    assert not curve.download.isEnabled()
    curve.editors[1][1].setValue(45.)
    assert curve.download.isEnabled()
    snap('two-measured', curve)
    assert curve.row['reference_kind']=='two_measured'
    assert len(curve.row['points'])==51
    assert abs(curve.row['points'][35]['logS']+1.58)<1.e-9
    curve.editors[0][2].setText('nan')
    assert curve.row is None and not curve.download.isEnabled()
    curve.close()
    print('Saved example, three temperature modes and screen view passed.',flush=True)
    if '--short' in sys.argv:
        return
    w.device_box.setCurrentIndex(w.device_box.findData('cpu'))
    w.input.setText('CC(=O)Nc1ccc(O)cc1')
    assert not w.temp_button.isEnabled() and not w.screen_button.isEnabled()
    w.target.setText('100')
    w.run_button.click()
    done()
    assert not w.example and len(w.profile_data)==6 and w.sample['model_version']=='1.4'
    assert w.screen_data['p_ge_10_mg_L']>0
    assert w.sample['device']=='cpu'
    w.tabs['literature'].click()
    assert '实验选项' in w.caveat.text() and '100' in w.target_label.text()
    snap('literature',w)
    w.tabs['intrinsic'].click()
    assert w.sample.get('intrinsic_support') is not None
    w.target.clear()
    for action in (w.open_screen,w.open_temperature):
        QTimer.singleShot(140,lambda:app.activeModalWidget().accept() if app.activeModalWidget() else None)
        action()
    ph = ScenarioDialog(w.profile_data['intrinsic'], w)
    ph.show()
    ph.kind.setCurrentIndex(1)
    ph.pka.setText('5.2')
    ph.span.setValue(.3)
    ph.ph.setValue(5.7)
    assert ph.export.isEnabled()
    ph.close()
    lab = LabDialog(w.profile_data['intrinsic'],w)
    lab.show()
    lab.mp.setText('135')
    lab.lp.setText('1.2')
    lab.estimate()
    assert lab.export.isEnabled()
    lab.close()
    w.input.setText('CC#N')
    w.run_button.click()
    done()
    assert w.screen_data['p_ge_10_mg_L'] is None
    tiny = ScreenDialog(w.screen_data,w)
    tiny.show()
    events()
    tiny.close()
    w.input.setText('CCO')
    w.run_button.click()
    done()
    assert 'error' not in w.sample and w.screen_data['error']=='screen_no_nitrogen'
    w.input.setText('CCO.O')
    w.run_button.click()
    done(bad=True)
    assert w.profile_data is None and not w.screen_button.isEnabled()
    w.input.setText('CC(=O)Nc1ccc(O)cc1')
    with tempfile.TemporaryDirectory() as tmp:
        for kind,n in [('',12),('screen74',2),('temperature',22)]:
            f = Path(tmp)/(kind+'-out.csv')
            w.submit([(1,'CCO'),(2,'CC#N')],str(f),kind)
            done()
            with f.open(encoding='utf-8-sig') as s:
                r = list(csv.DictReader(s))
            assert len(r)==n,(kind,len(r))
            if kind=='screen74':
                assert r[0]['error']=='screen_no_nitrogen' and not r[1]['p_ge_10_mg_L']
    w.run_button.click()
    done()
    w.tabs['literature'].click()
    w.mode.setCurrentIndex(w.mode.findData('graph13'))
    w.run_button.click()
    done()
    assert w.selected=='auto' and len(w.profile_data)==5 and w.sample['model_version']=='1.3'
    assert not w.screen_button.isVisible() and not w.tabs['literature'].isVisible()
    w.mode.setCurrentIndex(w.mode.findData('graph'))
    w.run_button.click()
    done()
    assert w.sample['model_version']=='1.4' and len(w.profile_data)==6
    print('Live CPU, target, six tabs, pH, laboratory inputs, validation, CSV and rollback passed.',flush=True)


try:
    test()
finally:
    w.close()
    events()
